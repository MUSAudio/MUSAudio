from pathlib import Path

import click
import numpy as np
from dataclasses import dataclass
import soundfile as sf
import torch
import torchaudio
from types import SimpleNamespace

def _namespace_from_checkpoint_metadata(checkpoint_path):
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    kwargs = checkpoint.get("metadata", {}).get("kwargs", {}) if isinstance(checkpoint, dict) else {}
    if not kwargs:
        raise ValueError(f"No AudioVAE config and no metadata.kwargs found in {checkpoint_path}")
    targs = SimpleNamespace(
        block_size=2048,
        n_layer=8,
        n_head=8,
        dim=512,
        intermediate_size=1536,
        n_local_heads=-1,
        head_dim=64,
        rope_base=10000,
        norm_eps=1e-5,
        dropout_rate=0.0,
        attn_dropout_rate=0.0,
        channels_first=True,
    )
    post_args = SimpleNamespace(**vars(targs))
    model = SimpleNamespace(
        targs=targs,
        post_module=SimpleNamespace(args=post_args, input_dim=kwargs.get("codebook_dim", 128), window_size=128, causal=True),
        quantizer=SimpleNamespace(
            input_dim=kwargs.get("latent_dim", 1024),
            n_codebooks=kwargs.get("n_codebooks", 16),
            codebook_size=kwargs.get("codebook_size", 1024),
            codebook_dim=kwargs.get("codebook_dim", 128),
            quantizer_dropout=kwargs.get("quantizer_dropout", False),
            downsample_factor=1,
            semantic_codebook_size=0,
        ),
        dac=SimpleNamespace(
            encoder_dim=kwargs.get("encoder_dim", 64),
            encoder_rates=kwargs.get("encoder_rates", [2, 8, 10, 12]),
            decoder_dim=kwargs.get("decoder_dim", 1536),
            decoder_rates=kwargs.get("decoder_rates", [12, 10, 8, 2]),
            sample_rate=kwargs.get("sample_rate", 48000),
            causal=True,
            encoder_transformer_layers=0,
            decoder_transformer_layers=0,
        ),
    )
    return SimpleNamespace(model=model, data={"audio_channels": kwargs.get("audio_channels", 1)})


def load_model_from_config(hps=None, checkpoint_path=None, device="cuda", ver=0):
    print("import ver vae")
    from MUSAudio.models.audiovae.modded_dac_vae import DAC, WindowLimitedTransformer, find_multiple, ModelArgs
    from MUSAudio.models.audiovae.vae import DownsampleVAE as DownsampleResidualVectorQuantize
    if hps is None:
        if checkpoint_path is None:
            raise ValueError("Either hps or checkpoint_path is required")
        hps = _namespace_from_checkpoint_metadata(checkpoint_path)

    # Get model config from nested structure
    model_cfg = hps.model if hasattr(hps, 'model') else hps
    data_cfg = getattr(hps, 'data', None)
    audio_channels = int(data_cfg.get('audio_channels', 1)) if data_cfg is not None else 1

    @dataclass
    class TModelArgs:
        block_size: int = model_cfg.targs.block_size
        n_layer: int = model_cfg.targs.n_layer
        n_head: int = model_cfg.targs.n_head
        dim: int = model_cfg.targs.dim
        intermediate_size: int = model_cfg.targs.intermediate_size
        n_local_heads: int = model_cfg.targs.n_local_heads
        head_dim: int = model_cfg.targs.head_dim
        rope_base: float = model_cfg.targs.rope_base
        norm_eps: float = model_cfg.targs.norm_eps
        dropout_rate: float = model_cfg.targs.dropout_rate
        attn_dropout_rate: float = model_cfg.targs.attn_dropout_rate
        channels_first: bool = model_cfg.targs.channels_first
        pos_embed_type: str = "rope"
        max_relative_position: int = 128

        def __post_init__(self):
            if self.n_local_heads == -1:
                self.n_local_heads = self.n_head
            if self.intermediate_size is None:
                hidden_dim = 4 * self.dim
                n_hidden = int(2 * hidden_dim / 3)
                self.intermediate_size = find_multiple(n_hidden, 256)
            assert self.pos_embed_type in ["rope", "conformer"]

    tranformer_config_quantizer = ModelArgs(
        block_size=model_cfg.post_module.args.block_size,
        n_layer=model_cfg.post_module.args.n_layer,
        n_head=model_cfg.post_module.args.n_head,
        dim=model_cfg.post_module.args.dim,
        intermediate_size=model_cfg.post_module.args.intermediate_size,
        n_local_heads=model_cfg.post_module.args.n_local_heads,
        head_dim=model_cfg.post_module.args.head_dim,
        rope_base=model_cfg.post_module.args.rope_base,
        norm_eps=model_cfg.post_module.args.norm_eps,
        dropout_rate=model_cfg.post_module.args.dropout_rate,
        attn_dropout_rate=model_cfg.post_module.args.attn_dropout_rate,
        channels_first=model_cfg.post_module.args.channels_first,
    )

    post_module = WindowLimitedTransformer(
        config=tranformer_config_quantizer,
        input_dim=model_cfg.post_module.input_dim,
        window_size=model_cfg.post_module.window_size,
        causal=model_cfg.post_module.causal,
    )

    pre_module = WindowLimitedTransformer(
        config=tranformer_config_quantizer,
        input_dim=model_cfg.post_module.input_dim,
        window_size=model_cfg.post_module.window_size,
        causal=model_cfg.post_module.causal,
    )

    quantizer = DownsampleResidualVectorQuantize(
        input_dim=model_cfg.quantizer.input_dim,
        n_codebooks=model_cfg.quantizer.n_codebooks,
        codebook_size=model_cfg.quantizer.codebook_size,
        codebook_dim=model_cfg.quantizer.codebook_dim,
        quantizer_dropout=model_cfg.quantizer.quantizer_dropout,
        downsample_factor=model_cfg.quantizer.downsample_factor,
        post_module=post_module,
        pre_module=pre_module,
        semantic_codebook_size=model_cfg.quantizer.semantic_codebook_size,
    )

    model = DAC(
        audio_channels=audio_channels,
        encoder_dim=model_cfg.dac.encoder_dim,
        encoder_rates=model_cfg.dac.encoder_rates,
        latent_dim=None,
        decoder_dim=model_cfg.dac.decoder_dim,
        decoder_rates=model_cfg.dac.decoder_rates,
        quantizer=quantizer,
        sample_rate=model_cfg.dac.sample_rate,
        causal=model_cfg.dac.causal,
        encoder_transformer_layers=model_cfg.dac.encoder_transformer_layers,
        decoder_transformer_layers=model_cfg.dac.decoder_transformer_layers,
        transformer_general_config=TModelArgs,
    )

    if checkpoint_path is not None:
        state_dict = torch.load(
            checkpoint_path, map_location=device, mmap=True, weights_only=True
        )
        if "model" in state_dict:
            state_dict = state_dict["model"]
        elif "state_dict" in state_dict:
            state_dict = state_dict["state_dict"]

        if any("generator" in k for k in state_dict):
            state_dict = {
                k.replace("generator.", ""): v
                for k, v in state_dict.items()
                if "generator." in k
            }

        result = model.load_state_dict(state_dict, strict=False, assign=True)
        print(f"Loaded model: {result}")

    model.to(device)
    return model
