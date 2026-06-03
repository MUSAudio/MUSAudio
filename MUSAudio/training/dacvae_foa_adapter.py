"""Adapters for using the DACVAE-FOA checkpoints in MUSAudio inference."""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Optional

import torch
from torch import nn


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DACVAE_FOA_CONFIG = str(REPO_ROOT / "hf_checkpoints" / "foa_dacvae" / "config.yaml")
DEFAULT_DACVAE_MONO_CKPT = str(REPO_ROOT / "hf_checkpoints" / "mono_dacvae" / "weights.pth")


def _ensure_audiovae_import_path() -> None:
    return None


def latest_dacvae_foa_checkpoint(save_dir: str) -> str:
    ckpts = glob.glob(os.path.join(save_dir, "G_*.pth"))
    if not ckpts:
        raise FileNotFoundError(f"No DACVAE-FOA checkpoints found in {save_dir}/G_*.pth")

    def step(path: str) -> int:
        stem = Path(path).stem
        try:
            return int(stem.split("_", 1)[1])
        except Exception:
            return -1

    return max(ckpts, key=step)


def dacvae_save_dir_from_config(config_path: str = DEFAULT_DACVAE_FOA_CONFIG) -> str:
    import yaml

    with open(config_path, "r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    return cfg["train"]["save_dir"]


class DACVAEFOAAdapter(nn.Module):
    """Expose DACVAE-FOA with the AudioVAE-like methods used by MUSAudio."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        self.encoder = model.encoder
        self.quantizer = model.quantizer
        self.encoder_hop = int(getattr(model, "hop_length", 1920))
        self.latent_dim = int(getattr(model, "latent_dim", 1024))
        self.foa_latent_dim = int(getattr(model.quantizer, "codebook_dim", 128))

    def encode_to_dist(self, audio_data: torch.Tensor) -> torch.Tensor:
        z = self.model.encoder(self.model._pad(audio_data.float()))
        mean, scale = self.model.quantizer.in_proj(z).chunk(2, dim=1)
        stdev = torch.nn.functional.softplus(scale) + 1e-4
        logvar = torch.log(stdev * stdev)
        return torch.cat([mean, logvar], dim=1)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        emb = self.model.quantizer.out_proj(z.float())
        if hasattr(self.model, "foa_output_head"):
            for layer in self.model.decoder.model:
                emb = layer(emb)
            return self.model.foa_output_head(emb)
        return self.model.decode(z.float())


def load_dacvae_mono(
    ckpt_path: str = DEFAULT_DACVAE_MONO_CKPT,
    audiovae_root: Optional[str] = None,
) -> nn.Module:
    _ensure_audiovae_import_path()
    from MUSAudio.models.audiovae.inference import load_model_from_config
    from MUSAudio.models.audiovae.audiovae_utils import get_hparams_from_file

    config_path = os.path.join(os.path.dirname(ckpt_path), "config.yaml")
    hps = get_hparams_from_file(config_path) if os.path.exists(config_path) else None
    model = load_model_from_config(hps=hps, checkpoint_path=ckpt_path, ver="vae", device="cpu")
    model.encoder_hop = int(getattr(model, "hop_length", 1920))
    return model


def convert_dacvae_to_foa(model: nn.Module, num_channels: int = 4) -> nn.Module:
    if getattr(model, "audio_channels", 1) == num_channels and hasattr(model, "foa_output_head"):
        return model
    if not hasattr(model, "decoder"):
        raise AttributeError("DACVAE model does not expose a decoder for FOA conversion")

    model.audio_channels = num_channels
    if hasattr(model, "dac"):
        model.dac.audio_channels = num_channels
    layers = getattr(model.decoder, "model", None)
    if layers is None or len(layers) == 0:
        raise AttributeError("DACVAE decoder does not expose decoder.model layers")
    last_layer = layers[-1]
    if not isinstance(last_layer, nn.Conv1d):
        raise TypeError(f"Expected decoder final layer to be Conv1d, got {type(last_layer)!r}")
    if last_layer.out_channels == num_channels:
        return model
    foa_head = nn.Conv1d(
        in_channels=last_layer.in_channels,
        out_channels=num_channels,
        kernel_size=last_layer.kernel_size,
        stride=last_layer.stride,
        padding=last_layer.padding,
        dilation=last_layer.dilation,
        groups=last_layer.groups,
        bias=last_layer.bias is not None,
        padding_mode=last_layer.padding_mode,
    )
    with torch.no_grad():
        foa_head.weight.copy_(last_layer.weight.repeat(num_channels, 1, 1)[:num_channels])
        if last_layer.bias is not None:
            foa_head.bias.copy_(last_layer.bias.repeat(num_channels)[:num_channels])
    layers[-1] = foa_head
    model.foa_output_head = foa_head
    return model


def load_dacvae_foa(
    ckpt_path: Optional[str] = None,
    mono_init_ckpt: str = DEFAULT_DACVAE_MONO_CKPT,
    dacvae_foa_config: str = DEFAULT_DACVAE_FOA_CONFIG,
    audiovae_root: Optional[str] = None,
) -> DACVAEFOAAdapter:
    _ensure_audiovae_import_path()
    model = load_dacvae_mono(mono_init_ckpt, audiovae_root=audiovae_root)
    model.eval()
    convert_dacvae_to_foa(model, num_channels=4)

    if ckpt_path is None or ckpt_path == "latest":
        ckpt_path = latest_dacvae_foa_checkpoint(dacvae_save_dir_from_config(dacvae_foa_config))

    checkpoint = torch.load(ckpt_path, map_location="cpu")
    state_dict = checkpoint.get("model", checkpoint.get("state_dict", checkpoint))
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    print(f"[DACVAE-FOA] loaded {ckpt_path} missing={len(missing)} unexpected={len(unexpected)}")

    model.encoder_hop = int(getattr(model, "hop_length", 1920))
    return DACVAEFOAAdapter(model.eval())
