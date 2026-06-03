#!/usr/bin/env python3
"""Generate FOA spatial audio from mono audio and a MUSAudio structured prompt.

This inference entrypoint mirrors scripts/train_sp_vae.sh / train_sp_vae.py setup:
- loads stage2_vae_multi.yaml
- builds FOA VAE, mono VAE initialized audio conditioner, T5Gemma features
- loads a trained stage-2 Lightning/model checkpoint
- samples the latent flow model and decodes FOA audio
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import torch
import torchaudio
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def resolve_path(path: str) -> str:
    if os.path.isabs(path):
        return path
    return str(REPO_ROOT / path)


def build_audio_vae(ckpt_path: str, eval_mode: bool = True):
    from MUSAudio.models.audiovae.audiovae_utils import get_hparams_from_file
    from MUSAudio.models.audiovae.inference import load_model_from_config

    ckpt_path = resolve_path(ckpt_path)
    config_path = os.path.join(os.path.dirname(ckpt_path), "config.yaml")
    hps = get_hparams_from_file(config_path)
    model = load_model_from_config(hps=hps, checkpoint_path=ckpt_path, ver="vae", device="cpu")
    return model.eval() if eval_mode else model.train()


def build_foa_vae(ckpt_path: str):
    return build_audio_vae(ckpt_path, eval_mode=True)


def build_mono_vae(ckpt_path: str):
    return build_audio_vae(ckpt_path, eval_mode=False)


@torch.no_grad()
def decode_foa_vae(foa_vae, foa_latent: torch.Tensor) -> torch.Tensor:
    z = foa_latent.permute(0, 2, 1).contiguous().float()
    wav = foa_vae.decode(z)
    return wav.cpu().float()


@torch.no_grad()
def flow_sample_spatial_multi(
    model,
    mono_wav: torch.Tensor,
    scene_f: torch.Tensor,
    scene_lens: torch.Tensor,
    src_text_f: torch.Tensor,
    src_text_lens: torch.Tensor,
    waypoints: torch.Tensor,
    wp_mask: torch.Tensor,
    active_mask: torch.Tensor,
    latent_length: int,
    num_steps: int = 20,
    cfg_scale: float = 3.0,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    from MUSAudio.models.nar_audio import get_nar_id2chunk

    batch_size = mono_wav.shape[0]
    if device is None:
        device = next(model.parameters()).device
    x = torch.randn(batch_size, latent_length, model.foa_latent_dim, device=device, dtype=dtype)
    id2chunk = get_nar_id2chunk(batch_size, latent_length, [latent_length] * batch_size, device)

    scene_len = scene_f.shape[1]
    null_scene_f = model.empty_scene_feat[:scene_len].unsqueeze(0).expand(batch_size, -1, -1).contiguous().to(device, dtype)
    null_scene_lens = torch.ones(batch_size, device=device, dtype=torch.long)
    null_src_f = torch.zeros_like(src_text_f)
    null_src_lens = torch.zeros_like(src_text_lens)
    null_waypoints = torch.zeros_like(waypoints)
    null_wp_mask = torch.zeros_like(wp_mask)
    null_active = torch.zeros_like(active_mask)
    drop_mono_cond = torch.cat([
        torch.zeros(batch_size, device=device, dtype=torch.bool),
        torch.ones(batch_size, device=device, dtype=torch.bool),
    ])

    dt = 1.0 / max(1, num_steps)
    device_type = device.type if hasattr(device, "type") else "cuda"
    for step in range(num_steps):
        t_value = torch.full((batch_size, latent_length), step / max(1, num_steps), device=device, dtype=dtype)
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=device_type == "cuda"):
            v_both = model(
                foa_noisy=torch.cat([x, x]),
                mono_wav=torch.cat([mono_wav, mono_wav]),
                t=torch.cat([t_value, t_value]),
                scene_f=torch.cat([scene_f, null_scene_f]),
                scene_lens=torch.cat([scene_lens, null_scene_lens]),
                src_text_f=torch.cat([src_text_f, null_src_f]),
                src_text_lens=torch.cat([src_text_lens, null_src_lens]),
                waypoints=torch.cat([waypoints, null_waypoints]),
                wp_mask=torch.cat([wp_mask, null_wp_mask]),
                active_mask=torch.cat([active_mask, null_active]),
                id2chunk=torch.cat([id2chunk, id2chunk]),
                drop_mono_cond=drop_mono_cond,
            )
        v_cond, v_uncond = v_both.to(dtype).chunk(2, dim=0)
        x = x + dt * (v_uncond + cfg_scale * (v_cond - v_uncond))
    return x


@torch.no_grad()
def build_multi_batch(
    items: list[dict[str, Any]],
    pad_len: int,
    feature_extractor,
    device: torch.device,
    dtype: torch.dtype,
    max_scene_len: int,
    max_src_len: int,
    n_max: int,
    k_max: int,
) -> tuple[torch.Tensor, ...]:
    batch_size = len(items)
    scene_texts = [item["scene_text"] for item in items]
    scene_f, scene_lens = feature_extractor.encode_t5_text(scene_texts)
    scene_f = scene_f[:, :max_scene_len].to(device, dtype)
    scene_lens = scene_lens.clamp(max=max_scene_len).to(device)

    flat_texts: list[str] = []
    idx_map: list[tuple[int, int]] = []
    for bidx, item in enumerate(items):
        for src_idx, src_text in enumerate(item.get("source_texts", [])[:n_max]):
            flat_texts.append(src_text)
            idx_map.append((bidx, src_idx))

    text_dim = scene_f.shape[-1]
    src_text_f = torch.zeros(batch_size, n_max, max_src_len, text_dim, device=device, dtype=dtype)
    src_text_lens = torch.zeros(batch_size, n_max, device=device, dtype=torch.long)
    if flat_texts:
        flat_f, flat_lens = feature_extractor.encode_t5_text(flat_texts)
        flat_f = flat_f[:, :max_src_len].to(device, dtype)
        flat_lens = flat_lens.clamp(max=max_src_len).to(device)
        for flat_idx, (bidx, src_idx) in enumerate(idx_map):
            src_text_f[bidx, src_idx, :flat_f.shape[1]] = flat_f[flat_idx]
            src_text_lens[bidx, src_idx] = flat_lens[flat_idx]

    waypoints = torch.zeros(batch_size, n_max, k_max, 4, device=device, dtype=dtype)
    wp_mask = torch.zeros(batch_size, n_max, k_max, device=device, dtype=torch.bool)
    for bidx, item in enumerate(items):
        for src_idx, wp_list in enumerate(item.get("waypoints", [])[:n_max]):
            for point_idx, (time_s, azimuth, elevation, distance) in enumerate(wp_list[:k_max]):
                waypoints[bidx, src_idx, point_idx] = torch.tensor([time_s, azimuth, elevation, distance], device=device, dtype=dtype)
                wp_mask[bidx, src_idx, point_idx] = True

    active_mask = torch.zeros(batch_size, n_max, pad_len, device=device, dtype=torch.bool)
    for bidx, item in enumerate(items):
        active = item.get("active_mask")
        if active is None:
            active_mask[bidx] = True
            continue
        active_tensor = torch.as_tensor(active, dtype=torch.bool, device=device)
        n_use = min(active_tensor.shape[0], n_max)
        t_use = min(active_tensor.shape[1], pad_len)
        active_mask[bidx, :n_use, :t_use] = active_tensor[:n_use, :t_use]

    return scene_f, scene_lens, src_text_f, src_text_lens, waypoints, wp_mask, active_mask


def load_json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def prompt_to_item(plan: dict[str, Any], latent_length: int, latent_hz: float, n_max: int) -> dict[str, Any]:
    scene_text = str(plan.get("scene") or "audio scene")
    sources = plan.get("sources") or []
    source_texts: list[str] = []
    waypoints: list[list[tuple[float, float, float, float]]] = []
    active = torch.zeros(n_max, latent_length, dtype=torch.bool)

    for idx, src in enumerate(sources[:n_max]):
        if not isinstance(src, dict):
            continue
        source_texts.append(str(src.get("description") or f"source {idx + 1}"))
        src_waypoints = []
        for point in src.get("trajectory") or []:
            if not isinstance(point, dict):
                continue
            src_waypoints.append(
                (
                    float(point.get("time", 0.0)),
                    float(point.get("azimuth", 0.0)),
                    float(point.get("elevation", 0.0)),
                    float(point.get("distance", 1.5)),
                )
            )
        if not src_waypoints:
            src_waypoints = [(0.0, 0.0, 0.0, 1.5)]
        waypoints.append(src_waypoints)

        segments = src.get("active_segments") or []
        if not segments:
            active[idx, :] = True
        for seg in segments:
            if not isinstance(seg, dict):
                continue
            start = max(0, min(latent_length, int(math.floor(float(seg.get("start", 0.0)) * latent_hz))))
            end = max(start + 1, min(latent_length, int(math.ceil(float(seg.get("end", 0.0)) * latent_hz))))
            active[idx, start:end] = True

    return {
        "scene_text": scene_text,
        "source_texts": source_texts,
        "waypoints": waypoints,
        "active_mask": active.numpy(),
        "latent_length": latent_length,
    }


def load_audio(path: str, sample_rate: int, duration: float | None = None) -> torch.Tensor:
    wav, sr = torchaudio.load(path)
    wav = wav.float()
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    if duration and duration > 0:
        target = int(round(duration * sample_rate))
        wav = wav[:, :target]
    peak = wav.abs().max().clamp_min(1e-6)
    if peak > 1.0:
        wav = wav / peak
    return wav


def build_model(cfg: dict[str, Any], mono_vae_ckpt: str):
    from MUSAudio.models.dfot_spatial_multi import DFoTSpatialMultiAudio

    mono_vae = build_mono_vae(mono_vae_ckpt)
    model = DFoTSpatialMultiAudio(
        foa_latent_dim=cfg.get("foa_latent_dim", 64),
        mono_latent_dim=cfg.get("mono_latent_dim", 64),
        text_dim=cfg.get("text_dim", 1024),
        hidden_dim=cfg.get("hidden_dim", 512),
        depth=cfg.get("depth", 18),
        fused_depth=cfg.get("fused_depth", 12),
        num_heads=cfg.get("num_heads", 16),
        mlp_ratio=cfg.get("mlp_ratio", 4.0),
        latent_seq_len=cfg.get("latent_seq_len", 512),
        chunk_size=cfg.get("chunk_size", 16),
        n_max_sources=cfg.get("n_max_sources", 3),
        k_max_waypoints=cfg.get("k_max_waypoints", 128),
        max_src_text_len=cfg.get("max_src_text_len", 128),
        max_scene_text_len=cfg.get("max_scene_text_len", 256),
        pos_fourier_freqs=cfg.get("pos_fourier_freqs", 8),
        audio_sample_rate=cfg.get("audio_sample_rate", 24000),
        downsampling_ratio=cfg.get("downsampling_ratio", 1920),
    )
    model.init_mono_audio_encoder_from_vae(mono_vae)
    return model


def load_stage2_checkpoint(model: torch.nn.Module, ckpt_path: str) -> None:
    ckpt = torch.load(ckpt_path, map_location="cpu")
    state = ckpt.get("state_dict", ckpt)
    if any(k.startswith("model.") for k in state):
        state = {k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"[Stage2] loaded {ckpt_path}; missing={len(missing)}, unexpected={len(unexpected)}")


def main() -> int:
    parser = argparse.ArgumentParser(description="MUSAudio FOA generation from mono audio + structured prompt")
    parser.add_argument("--config", default="configs/stage2_dacvae_foa_multi.yaml")
    parser.add_argument("--mono_audio", required=True)
    parser.add_argument("--structured_prompt", required=True)
    parser.add_argument("--stage2_ckpt", default="hf_checkpoints/stage2_model/model.ckpt", help="Lightning .ckpt or model state dict for DFoTSpatialMultiAudio")
    parser.add_argument("--output", required=True, help="Output FOA wav path")
    parser.add_argument("--foa_vae_ckpt", default=None)
    parser.add_argument("--mono_vae_ckpt", default=None)
    parser.add_argument("--t5_model_path", default=None)
    parser.add_argument("--duration", type=float, default=None)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--cfg_scale", type=float, default=3.0)
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cuda"))
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg_path = resolve_path(args.config)
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if args.foa_vae_ckpt:
        cfg["foa_vae_ckpt"] = args.foa_vae_ckpt
    if args.mono_vae_ckpt:
        cfg["mono_vae_ckpt"] = args.mono_vae_ckpt
    if args.t5_model_path:
        cfg["t5_model_path"] = args.t5_model_path

    device = torch.device(args.device)
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    sample_rate = int(cfg.get("audio_sample_rate", 24000))
    downsampling_ratio = int(cfg.get("downsampling_ratio", 1920))
    latent_hz = float(cfg.get("foa_latent_hz", sample_rate / downsampling_ratio))
    chunk_size = int(cfg.get("chunk_size", 16))
    n_max = int(cfg.get("n_max_sources", 3))

    mono_wav = load_audio(args.mono_audio, sample_rate, args.duration)
    duration_sec = mono_wav.shape[-1] / sample_rate
    latent_length = max(1, math.ceil(duration_sec * latent_hz))
    pad_len = math.ceil(latent_length / chunk_size) * chunk_size
    target_samples = pad_len * downsampling_ratio
    if mono_wav.shape[-1] < target_samples:
        mono_wav = torch.nn.functional.pad(mono_wav, (0, target_samples - mono_wav.shape[-1]))
    else:
        mono_wav = mono_wav[:, :target_samples]

    print(f"[Input] duration={duration_sec:.3f}s latent_length={latent_length} pad_len={pad_len}")

    foa_vae = build_foa_vae(resolve_path(cfg["foa_vae_ckpt"])).to(device).eval()
    model = build_model(cfg, resolve_path(cfg.get("mono_vae_ckpt", "hf_checkpoints/mono_dacvae/weights.pth")))
    load_stage2_checkpoint(model, resolve_path(args.stage2_ckpt))
    model.to(device).eval()

    from MUSAudio.models.feature_extractor import FeaturesUtils

    feature_extractor = FeaturesUtils(
        t5_model_path=cfg.get("t5_model_path", "ext_weights/t5gemma-l-l-ul2-it"),
        text_encoder_for_gen="t5",
        audiovae_ckpt=None,
        use_qwen3_audio_encoder=False,
    ).to(device).eval().requires_grad_(False)

    plan = load_json(args.structured_prompt)
    item = prompt_to_item(plan, pad_len, latent_hz, n_max)
    conditions = build_multi_batch(
        [item],
        pad_len,
        feature_extractor,
        device=device,
        dtype=dtype,
        max_scene_len=int(cfg.get("max_scene_text_len", 256)),
        max_src_len=int(cfg.get("max_src_text_len", 128)),
        n_max=n_max,
        k_max=int(cfg.get("k_max_waypoints", 128)),
    )

    with torch.no_grad():
        gen_lat = flow_sample_spatial_multi(
            model=model,
            mono_wav=mono_wav.unsqueeze(0).to(device),
            scene_f=conditions[0],
            scene_lens=conditions[1],
            src_text_f=conditions[2],
            src_text_lens=conditions[3],
            waypoints=conditions[4],
            wp_mask=conditions[5],
            active_mask=conditions[6],
            latent_length=pad_len,
            num_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            device=device,
            dtype=dtype,
        )
        gen_wav = decode_foa_vae(foa_vae, gen_lat.float())[0]

    out_len = int(round(duration_sec * sample_rate))
    gen_wav = gen_wav[:, :out_len].clamp(-1, 1).cpu()
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    torchaudio.save(str(output), gen_wav, sample_rate)
    print(f"[MUSAudioGenerate] wrote FOA wav: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
