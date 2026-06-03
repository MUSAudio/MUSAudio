from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from MUSAudio.models.nar_audio import get_nar_id2chunk

N_MAX_SOURCES = 3
K_MAX_WAYPOINTS = 128


def _direction_label(az: float, el: float) -> str:
    az_n = ((az + 180) % 360) - 180
    if -22.5 < az_n <= 22.5:
        h = "front"
    elif 22.5 < az_n <= 67.5:
        h = "front-left"
    elif 67.5 < az_n <= 112.5:
        h = "left"
    elif 112.5 < az_n <= 157.5:
        h = "rear-left"
    elif az_n > 157.5 or az_n <= -157.5:
        h = "rear"
    elif -157.5 < az_n <= -112.5:
        h = "rear-right"
    elif -112.5 < az_n <= -67.5:
        h = "right"
    else:
        h = "front-right"
    if el >= 50:
        v = "overhead"
    elif el >= 20:
        v = "upper"
    elif el <= -50:
        v = "below"
    elif el <= -20:
        v = "lower"
    else:
        v = ""
    return f"{v} {h}".strip() if v else h


def _build_scene_text(item: Dict[str, Any]) -> str:
    room = item.get("room", {})
    dims = room.get("dimensions_m", [4.0, 4.0, 2.8])
    absorption = room.get("absorption", 0.3)
    room_label = room.get("label", room.get("type", "room"))
    mic_label = (room.get("mic_position") or {}).get("label", "")
    n_src = item.get("num_sources", len(item.get("sources", [])))
    src_word = "sources" if n_src != 1 else "source"
    mic_str = f", microphone {mic_label}" if mic_label else ""
    return (
        f"{n_src} audio {src_word} in a {room_label} "
        f"({dims[0]:.1f}×{dims[1]:.1f}×{dims[2]:.1f}m, "
        f"absorption {absorption:.2f}{mic_str})."
    )


def _build_source_text(src: Dict[str, Any], idx: int) -> str:
    src_type = src.get("type", "speech")
    is_dynamic = src.get("is_dynamic", False)
    segs = src.get("active_segments", [])
    seg_str = ", ".join(f"{s:.1f}-{e:.1f}s" for s, e in segs) if segs else "full"

    if is_dynamic:
        traj = src.get("trajectory", {})
        pts = sorted(traj.get("points", []), key=lambda p: p.get("time_s", 0))
        if pts:
            n = len(pts)
            idxs = [0, n // 2, n - 1] if n >= 3 else list(range(n))
            keypts = [pts[i] for i in dict.fromkeys(idxs)]
            steps = []
            for point in keypts:
                direction = _direction_label(point.get("azimuth_deg", 0), point.get("elevation_deg", 0))
                steps.append(f"{direction}@{point.get('time_s', 0):.0f}s")
            pos_str = "moving " + " → ".join(steps)
        else:
            pos_str = "dynamic"
    else:
        pos = src.get("position", {})
        az = pos.get("azimuth_deg", 0.0)
        el = pos.get("elevation_deg", 0.0)
        dist = pos.get("distance_m", 1.0)
        pos_str = f"{_direction_label(az, el)} (az {az:.0f}°, el {el:.0f}°, {dist:.1f}m)"

    label = chr(ord("A") + idx)
    if src_type == "speech":
        lang = src.get("language", "")
        lang_str = f"{lang} " if lang else ""
        return f"Source {label} ({lang_str}speech): {pos_str}; active {seg_str}."
    keyword = src.get("keyword", "sound effect")
    return f"Source {label} (sound effect, {keyword}): {pos_str}; active {seg_str}."


def _extract_waypoints(src: Dict[str, Any], duration: float) -> List[Tuple[float, float, float, float]]:
    if src.get("is_dynamic", False):
        traj = src.get("trajectory", {})
        pts = sorted(traj.get("points", []), key=lambda p: p.get("time_s", 0.0))
        waypoints = []
        for point in pts:
            time_s = min(max(float(point.get("time_s", 0.0)), 0.0), duration)
            waypoints.append((
                time_s,
                float(point.get("azimuth_deg", 0.0)),
                float(point.get("elevation_deg", 0.0)),
                float(point.get("distance_m", 1.0)),
            ))
        return waypoints or [(duration / 2, 0.0, 0.0, 1.0)]
    pos = src.get("position", {})
    return [(
        duration / 2,
        float(pos.get("azimuth_deg", 0.0)),
        float(pos.get("elevation_deg", 0.0)),
        float(pos.get("distance_m", 1.0)),
    )]


def _build_active_mask(src: Dict[str, Any], duration: float, latent_length: int, frame_dt: Optional[float] = None) -> np.ndarray:
    segs = src.get("active_segments", [])
    mask = np.zeros(latent_length, dtype=bool)
    if not segs:
        mask[:] = True
        return mask
    if frame_dt is None:
        frame_dt = duration / max(latent_length, 1)
    frame_times = (np.arange(latent_length, dtype=np.float32) + 0.5) * float(frame_dt)
    for start, end in segs:
        mask |= (frame_times >= start) & (frame_times < end)
    return mask


def _normalize_foa_global_peak(wav: torch.Tensor, target_peak: float = 0.95) -> torch.Tensor:
    max_val = wav.abs().max()
    if max_val > 0:
        wav = wav / max_val * target_peak
    return wav


def _trim_or_pad(tensor: torch.Tensor, target: int, dim: int) -> torch.Tensor:
    current = tensor.shape[dim]
    if current == target:
        return tensor
    if current > target:
        index = [slice(None)] * tensor.dim()
        index[dim] = slice(0, target)
        return tensor[tuple(index)]
    pad_shape = list(tensor.shape)
    pad_shape[dim] = target - current
    pad = torch.zeros(*pad_shape, device=tensor.device, dtype=tensor.dtype)
    return torch.cat([tensor, pad], dim=dim)


@torch.no_grad()
def _decode_foa_vae(foa_vae, foa_latent: torch.Tensor) -> torch.Tensor:
    z = foa_latent.permute(0, 2, 1).contiguous().float()
    wav = foa_vae.decode(z)
    return wav.cpu().float()


@torch.no_grad()
def flow_sample_spatial_multi(
    model,
    mono_wav: Optional[torch.Tensor],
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
    device: Optional[torch.device] = None,
    dtype: torch.dtype = torch.bfloat16,
    mono_latent: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if mono_wav is not None:
        batch_size = mono_wav.shape[0]
    elif mono_latent is not None:
        batch_size = mono_latent.shape[0]
    else:
        raise RuntimeError("Either mono_wav or mono_latent must be provided")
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
    autocast_enabled = device_type == "cuda"
    for step in range(num_steps):
        t_value = torch.full((batch_size, latent_length), step / max(1, num_steps), device=device, dtype=dtype)
        with torch.autocast(device_type=device_type, dtype=dtype, enabled=autocast_enabled):
            mono_wav_both = None if mono_wav is None else torch.cat([mono_wav, mono_wav])
            mono_latent_both = None if mono_latent is None else torch.cat([mono_latent, mono_latent])
            v_both = model(
                foa_noisy=torch.cat([x, x]),
                mono_wav=mono_wav_both,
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
                mono_latent=mono_latent_both,
            )
        v_cond, v_uncond = v_both.to(dtype).chunk(2, dim=0)
        x = x + dt * (v_uncond + cfg_scale * (v_cond - v_uncond))
    return x


@torch.no_grad()
def _build_multi_batch(
    items: List[dict],
    pad_len: int,
    feature_extractor,
    device: torch.device,
    dtype: torch.dtype,
    max_scene_len: int = 256,
    max_src_len: int = 128,
    n_max: int = N_MAX_SOURCES,
    k_max: int = K_MAX_WAYPOINTS,
) -> Tuple[torch.Tensor, ...]:
    batch_size = len(items)
    scene_texts = [item["scene_text"] for item in items]
    scene_f, scene_lens = feature_extractor.encode_t5_text(scene_texts)
    scene_f = scene_f[:, :max_scene_len].to(device, dtype)
    scene_lens = scene_lens.clamp(max=max_scene_len).to(device)

    flat_texts: List[str] = []
    idx_map: List[Tuple[int, int]] = []
    for batch_idx, item in enumerate(items):
        for source_idx, text in enumerate(item.get("source_texts", [])[:n_max]):
            flat_texts.append(text)
            idx_map.append((batch_idx, source_idx))

    text_dim = scene_f.shape[-1]
    src_text_f = torch.zeros(batch_size, n_max, max_src_len, text_dim, device=device, dtype=dtype)
    src_text_lens = torch.zeros(batch_size, n_max, device=device, dtype=torch.long)
    if flat_texts:
        flat_f, flat_lens = feature_extractor.encode_t5_text(flat_texts)
        flat_f = flat_f[:, :max_src_len].to(device, dtype)
        flat_lens = flat_lens.clamp(max=max_src_len).to(device)
        for flat_idx, (batch_idx, source_idx) in enumerate(idx_map):
            src_text_f[batch_idx, source_idx, :flat_f.shape[1]] = flat_f[flat_idx]
            src_text_lens[batch_idx, source_idx] = flat_lens[flat_idx]

    waypoints = torch.zeros(batch_size, n_max, k_max, 4, device=device, dtype=dtype)
    wp_mask = torch.zeros(batch_size, n_max, k_max, device=device, dtype=torch.bool)
    for batch_idx, item in enumerate(items):
        for source_idx, wp_list in enumerate(item.get("waypoints", [])[:n_max]):
            for waypoint_idx, (time_s, az, el, dist) in enumerate(wp_list[:k_max]):
                waypoints[batch_idx, source_idx, waypoint_idx] = torch.tensor([time_s, az, el, dist], device=device, dtype=dtype)
                wp_mask[batch_idx, source_idx, waypoint_idx] = True

    active_mask = torch.zeros(batch_size, n_max, pad_len, device=device, dtype=torch.bool)
    for batch_idx, item in enumerate(items):
        item_mask = item.get("active_mask")
        if item_mask is None:
            active_mask[batch_idx] = True
            continue
        n_src, t_src = item_mask.shape
        n_use = min(n_src, n_max)
        t_use = min(t_src, pad_len)
        active_mask[batch_idx, :n_use, :t_use] = torch.from_numpy(item_mask[:n_use, :t_use]).to(device)

    return scene_f, scene_lens, src_text_f, src_text_lens, waypoints, wp_mask, active_mask
