#!/usr/bin/env python3
"""Run MUSAudio DACVAE-FOA inference on STARSS CSV/W-channel test pairs.

The script reads STARSS metadata CSV files in the official format:
    frame, class_index, source_index, azimuth_deg, elevation_deg, distance_cm
and the same-stem 4-channel FOA wav.  It uses only the W channel (channel 0) as
mono conditioning, converts CSV labels into the same scene/source text,
waypoints, and active_mask tensors used by train_sp_dacvae_foa.sh, then saves
FOA generations to an output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np
import torch
import torchaudio
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from MUSAudio.models.feature_extractor import FeaturesUtils
from MUSAudio.models.dfot_spatial_multi import DFoTSpatialMultiAudio
from MUSAudio.training.dacvae_foa_adapter import load_dacvae_foa, load_dacvae_mono
from MUSAudio.inference_utils import (
    _build_active_mask,
    _build_multi_batch,
    _build_scene_text,
    _build_source_text,
    _decode_foa_vae,
    _extract_waypoints,
    _normalize_foa_global_peak,
    _trim_or_pad,
    flow_sample_spatial_multi,
)

STARSS_CLASSES = {
    0: "female speech",
    1: "male speech",
    2: "clapping",
    3: "telephone",
    4: "laughter",
    5: "domestic sounds",
    6: "walk, footsteps",
    7: "door, open or close",
    8: "music",
    9: "musical instrument",
    10: "water tap, faucet",
    11: "bell",
    12: "knock",
}
SPEECH_CLASSES = {0: "female", 1: "male"}
FRAME_SECONDS = 0.1


def natural_key(path: Path) -> Tuple[Any, ...]:
    return tuple(int(part) if part.isdigit() else part for part in re.split(r"(\d+)", path.name))


def find_latest_checkpoint(ckpt_dir: Path) -> Path:
    candidates = sorted(ckpt_dir.glob("*.ckpt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No .ckpt files found in {ckpt_dir}")
    last = [path for path in candidates if path.name.startswith("last")]
    return last[-1] if last else candidates[-1]


def load_config(path: Path, args: argparse.Namespace) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    if args.foa_vae_ckpt:
        cfg["foa_vae_ckpt"] = args.foa_vae_ckpt
    if args.mono_vae_ckpt:
        cfg["mono_vae_ckpt"] = args.mono_vae_ckpt
    if args.t5_model_path:
        cfg["t5_model_path"] = args.t5_model_path
    return cfg


def build_model(cfg: Dict[str, Any], device: torch.device, no_mono: bool) -> DFoTSpatialMultiAudio:
    model = DFoTSpatialMultiAudio(
        foa_latent_dim=cfg.get("foa_latent_dim", 128),
        mono_latent_dim=cfg.get("mono_latent_dim", 128),
        text_dim=cfg.get("text_dim", 1024),
        hidden_dim=cfg.get("hidden_dim", 512),
        depth=cfg.get("depth", 18),
        fused_depth=cfg.get("fused_depth", 12),
        num_heads=cfg.get("num_heads", 16),
        mlp_ratio=cfg.get("mlp_ratio", 4.0),
        latent_seq_len=cfg.get("latent_seq_len", 1024),
        chunk_size=cfg.get("chunk_size", 16),
        n_max_sources=cfg.get("n_max_sources", 3),
        k_max_waypoints=cfg.get("k_max_waypoints", 128),
        max_src_text_len=cfg.get("max_src_text_len", 128),
        max_scene_text_len=cfg.get("max_scene_text_len", 256),
        pos_fourier_freqs=cfg.get("pos_fourier_freqs", 8),
        audio_sample_rate=cfg.get("audio_sample_rate", 24000),
        downsampling_ratio=cfg.get("downsampling_ratio", 1920),
    )
    mono_vae_ckpt = cfg.get("mono_vae_ckpt")
    if not no_mono and mono_vae_ckpt:
        mono_vae = load_dacvae_mono(mono_vae_ckpt)
        model.init_mono_audio_encoder_from_vae(mono_vae)
        print(f"[Mono] initialized from {mono_vae_ckpt}")
    return model.to(device).eval()


def load_spatial_checkpoint(model: DFoTSpatialMultiAudio, ckpt_path: Path) -> None:
    checkpoint = torch.load(str(ckpt_path), map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    if any(key.startswith("model.") for key in state):
        weights = {key[len("model."):]: value for key, value in state.items() if key.startswith("model.")}
    else:
        weights = state
    missing, unexpected = model.load_state_dict(weights, strict=False)
    print(f"[MUSAudio] loaded {ckpt_path} missing={len(missing)} unexpected={len(unexpected)}")


def read_starss_csv(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        for line_no, row in enumerate(reader, start=1):
            if not row or row[0].strip().startswith("#"):
                continue
            if len(row) < 5:
                raise ValueError(f"{path}:{line_no} has {len(row)} columns; expected at least 5")
            frame = int(row[0])
            class_idx = int(row[1])
            source_idx = int(row[2])
            azimuth = float(row[3])
            elevation = float(row[4])
            distance_cm = float(row[5]) if len(row) > 5 and row[5].strip() else 100.0
            rows.append(
                {
                    "frame": frame,
                    "class_idx": class_idx,
                    "source_idx": source_idx,
                    "azimuth": azimuth,
                    "elevation": elevation,
                    "distance_m": distance_cm / 100.0,
                }
            )
    return rows


def contiguous_segments(frames: Iterable[int]) -> List[Tuple[float, float]]:
    unique = sorted(set(int(frame) for frame in frames))
    if not unique:
        return []
    segments: List[Tuple[float, float]] = []
    start = prev = unique[0]
    for frame in unique[1:]:
        if frame == prev + 1:
            prev = frame
            continue
        segments.append((start * FRAME_SECONDS, (prev + 1) * FRAME_SECONDS))
        start = prev = frame
    segments.append((start * FRAME_SECONDS, (prev + 1) * FRAME_SECONDS))
    return segments


def median_position(rows: List[Dict[str, Any]]) -> Dict[str, float]:
    return {
        "azimuth_deg": float(np.median([row["azimuth"] for row in rows])),
        "elevation_deg": float(np.median([row["elevation"] for row in rows])),
        "distance_m": float(np.median([row["distance_m"] for row in rows])),
    }


def compress_waypoints(rows: List[Dict[str, Any]], max_points: int) -> List[Dict[str, float]]:
    by_frame: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_frame[int(row["frame"])].append(row)
    points = []
    for frame in sorted(by_frame):
        grouped = by_frame[frame]
        points.append(
            {
                "time_s": frame * FRAME_SECONDS,
                **median_position(grouped),
            }
        )
    if len(points) <= max_points:
        return points
    indices = np.linspace(0, len(points) - 1, max_points).round().astype(int)
    return [points[int(idx)] for idx in sorted(set(indices))]


def source_type_and_keyword(class_idx: int) -> Tuple[str, str, str]:
    class_name = STARSS_CLASSES.get(class_idx, f"class {class_idx}")
    if class_idx in SPEECH_CLASSES:
        return "speech", class_name, SPEECH_CLASSES[class_idx]
    return "sound_effect", class_name, ""


def csv_to_training_item(
    csv_path: Path,
    wav_path: Path,
    duration: float,
    latent_length: int,
    max_sources: int,
    max_waypoints: int,
    foa_latent_hz: float,
) -> Dict[str, Any]:
    rows = read_starss_csv(csv_path)
    if not rows:
        raise ValueError(f"No active STARSS labels in {csv_path}")

    grouped: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[(row["source_idx"], row["class_idx"])].append(row)

    source_groups = sorted(
        grouped.items(),
        key=lambda kv: (-len(set(row["frame"] for row in kv[1])), kv[0][0], kv[0][1]),
    )[:max_sources]

    sources: List[Dict[str, Any]] = []
    for (source_idx, class_idx), group_rows in source_groups:
        src_type, keyword, language = source_type_and_keyword(class_idx)
        segments = contiguous_segments(row["frame"] for row in group_rows)
        position = median_position(group_rows)
        waypoints = compress_waypoints(group_rows, max_waypoints)
        is_dynamic = len({(row["azimuth"], row["elevation"], row["distance_m"]) for row in group_rows}) > 1
        source: Dict[str, Any] = {
            "source_index": source_idx,
            "class_index": class_idx,
            "class_name": STARSS_CLASSES.get(class_idx, f"class {class_idx}"),
            "type": src_type,
            "keyword": keyword,
            "is_dynamic": bool(is_dynamic),
            "active_segments": [(float(s), float(e)) for s, e in segments],
            "position": position,
        }
        if language:
            source["language"] = language
        if is_dynamic:
            source["trajectory"] = {"points": waypoints}
        sources.append(source)

    item: Dict[str, Any] = {
        "scene_id": csv_path.stem,
        "wav_path": str(wav_path),
        "duration": float(duration),
        "num_sources": len(sources),
        "room": {
            "label": "STARSS23 room",
            "type": "STARSS23 room",
            "dimensions_m": [4.0, 4.0, 2.8],
            "absorption": 0.30,
            "mic_position": {"label": "FOA microphone"},
        },
        "sources": sources,
    }
    return {
        "scene_id": item["scene_id"],
        "scene_text": _build_scene_text(item),
        "source_texts": [_build_source_text(src, idx) for idx, src in enumerate(sources)],
        "waypoints": [_extract_waypoints(src, duration) for src in sources],
        "active_mask": np.stack(
            [_build_active_mask(src, duration, latent_length, frame_dt=1.0 / foa_latent_hz) for src in sources],
            axis=0,
        ),
        "num_sources": len(sources),
        "duration": float(duration),
        "latent_length": int(latent_length),
        "metadata": item,
    }


def load_foa_wav(path: Path, sample_rate: int) -> torch.Tensor:
    wav, sr = torchaudio.load(str(path))
    if wav.shape[0] != 4:
        raise ValueError(f"{path} has {wav.shape[0]} channels; expected 4-channel FOA")
    wav = wav.float()
    if sr != sample_rate:
        wav = torchaudio.functional.resample(wav, sr, sample_rate)
    return _normalize_foa_global_peak(wav, target_peak=0.95)


def save_jsonl(path: Path, records: Iterable[Dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def run_batch(
    batch_items: List[Dict[str, Any]],
    model: DFoTSpatialMultiAudio,
    foa_vae,
    feature_extractor: FeaturesUtils,
    output_dir: Path,
    sample_rate: int,
    downsampling_ratio: int,
    chunk_size: int,
    num_steps: int,
    cfg_scale: float,
    dtype: torch.dtype,
    device: torch.device,
    max_scene_len: int,
    max_src_len: int,
    n_max: int,
    k_max: int,
) -> None:
    pad_len = math.ceil(max(item["latent_length"] for item in batch_items) / chunk_size) * chunk_size
    max_wav = pad_len * downsampling_ratio
    mono_wavs = []
    for item in batch_items:
        wav = _trim_or_pad(item["foa_wav"], max_wav, dim=-1)
        mono_wavs.append(wav[:1])
    mono_wav_b = torch.stack(mono_wavs, dim=0).to(device)

    conditions = _build_multi_batch(
        batch_items,
        pad_len,
        feature_extractor,
        device=device,
        dtype=dtype,
        max_scene_len=max_scene_len,
        max_src_len=max_src_len,
        n_max=n_max,
        k_max=k_max,
    )
    gen_lat_b = flow_sample_spatial_multi(
        model=model,
        mono_wav=mono_wav_b,
        scene_f=conditions[0],
        scene_lens=conditions[1],
        src_text_f=conditions[2],
        src_text_lens=conditions[3],
        waypoints=conditions[4],
        wp_mask=conditions[5],
        active_mask=conditions[6],
        latent_length=pad_len,
        num_steps=num_steps,
        cfg_scale=cfg_scale,
        device=device,
        dtype=dtype,
    )
    gen_wav_b = _decode_foa_vae(foa_vae, gen_lat_b.float())
    for idx, item in enumerate(batch_items):
        target_len = item["latent_length"] * downsampling_ratio
        gen = gen_wav_b[idx, :, :target_len].cpu().float()
        out_wav = output_dir / f"{item['scene_id']}.wav"
        torchaudio.save(str(out_wav), gen, sample_rate)
        print(f"[Saved] {out_wav}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer MUSAudio DACVAE-FOA on STARSS gt_wav_gt_csv")
    parser.add_argument("--input_dir", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--checkpoint", default="hf_checkpoints/stage2_model/model.ckpt")
    parser.add_argument("--config", default="configs/stage2_dacvae_foa_multi.yaml")
    parser.add_argument("--foa_vae_ckpt", default=None)
    parser.add_argument("--mono_vae_ckpt", default="hf_checkpoints/mono_dacvae/weights.pth")
    parser.add_argument("--t5_model_path", default=None)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--num_steps", type=int, default=20)
    parser.add_argument("--cfg_scale", type=float, default=1.0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--copy_ref", action="store_true", help="Also save normalized reference FOA wav as *_ref.wav")
    parser.add_argument("--copy_csv", action="store_true", help="Copy input CSV to output dir (for eval pipeline)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.is_dir():
        ckpt_path = find_latest_checkpoint(ckpt_path)

    cfg = load_config(Path(args.config), args)
    sample_rate = int(cfg.get("audio_sample_rate", 24000))
    foa_latent_hz = float(cfg.get("foa_latent_hz", 25.0))
    downsampling_ratio = int(cfg.get("downsampling_ratio", 1920))
    chunk_size = int(cfg.get("chunk_size", 16))
    n_max = int(cfg.get("n_max_sources", 3))
    k_max = int(cfg.get("k_max_waypoints", 128))
    max_scene_len = int(cfg.get("max_scene_text_len", 256))
    max_src_len = int(cfg.get("max_src_text_len", 128))
    no_mono = bool(cfg.get("no_mono", False))
    dtype = torch.bfloat16 if torch.cuda.is_available() and str(args.device).startswith("cuda") else torch.float32
    device = torch.device(args.device)

    foa_vae = load_dacvae_foa(
        ckpt_path=cfg.get("foa_vae_ckpt", "latest"),
        mono_init_ckpt=cfg.get("dacvae_foa_init_ckpt"),
        dacvae_foa_config=cfg.get("dacvae_foa_config"),
    ).to(device).eval()
    feature_extractor = FeaturesUtils(
        t5_model_path=cfg.get("t5_model_path", "ext_weights/t5gemma-l-l-ul2-it"),
        text_encoder_for_gen="t5",
        audiovae_ckpt=None,
        use_qwen3_audio_encoder=False,
    ).to(device).eval().requires_grad_(False)
    model = build_model(cfg, device=device, no_mono=no_mono)
    load_spatial_checkpoint(model, ckpt_path)

    csv_paths = sorted(input_dir.glob("*.csv"), key=natural_key)
    if args.limit > 0:
        csv_paths = csv_paths[: args.limit]
    if not csv_paths:
        raise FileNotFoundError(f"No CSV files found in {input_dir}")

    prompt_records: List[Dict[str, Any]] = []
    pending: List[Dict[str, Any]] = []
    with torch.no_grad():
        for csv_path in csv_paths:
            wav_path = csv_path.with_suffix(".wav")
            if not wav_path.exists():
                print(f"[Skip] missing wav for {csv_path}")
                continue
            foa_wav = load_foa_wav(wav_path, sample_rate)
            duration = foa_wav.shape[-1] / sample_rate
            latent_length = max(1, int(duration * foa_latent_hz))

            csv_rows = read_starss_csv(csv_path)
            if not csv_rows:
                out_wav = output_dir / f"{csv_path.stem}.wav"
                torchaudio.save(str(out_wav), foa_wav, sample_rate)
                print(f"[Copy] {csv_path.stem}: empty CSV, copied input FOA directly")
                continue

            item = csv_to_training_item(
                csv_path=csv_path,
                wav_path=wav_path,
                duration=duration,
                latent_length=latent_length,
                max_sources=n_max,
                max_waypoints=k_max,
                foa_latent_hz=foa_latent_hz,
            )
            item["foa_wav"] = foa_wav
            prompt_records.append(
                {
                    "scene_id": item["scene_id"],
                    "wav_path": str(wav_path),
                    "csv_path": str(csv_path),
                    "duration": item["duration"],
                    "scene_text": item["scene_text"],
                    "source_texts": item["source_texts"],
                    "metadata": item["metadata"],
                }
            )
            if args.copy_ref:
                torchaudio.save(str(output_dir / f"{item['scene_id']}_ref.wav"), foa_wav, sample_rate)
            if args.copy_csv:
                import shutil
                shutil.copy2(str(csv_path), str(output_dir / f"{csv_path.stem}.csv"))
            pending.append(item)
            if len(pending) >= args.batch_size:
                run_batch(
                    pending,
                    model,
                    foa_vae,
                    feature_extractor,
                    output_dir,
                    sample_rate,
                    downsampling_ratio,
                    chunk_size,
                    args.num_steps,
                    args.cfg_scale,
                    dtype,
                    device,
                    max_scene_len,
                    max_src_len,
                    n_max,
                    k_max,
                )
                pending.clear()
        if pending:
            run_batch(
                pending,
                model,
                foa_vae,
                feature_extractor,
                output_dir,
                sample_rate,
                downsampling_ratio,
                chunk_size,
                args.num_steps,
                args.cfg_scale,
                dtype,
                device,
                max_scene_len,
                max_src_len,
                n_max,
                k_max,
            )

    save_jsonl(output_dir / "starss_prompts.jsonl", prompt_records)
    print(f"[Done] generated {len(prompt_records)} files into {output_dir}")
    print(f"[Done] prompt metadata: {output_dir / 'starss_prompts.jsonl'}")


if __name__ == "__main__":
    main()
