"""
Rotary Position Embeddings for DFoT Audio model.
Migrated from X2Audio/megatron/model/mm/ext/rotary_embeddings.py
"""

from typing import Union
import torch
from einops import rearrange
from torch import Tensor


def compute_rope_rotations(length: int,
                           dim: int,
                           theta: int,
                           *,
                           freq_scaling: float = 1.0,
                           dtype: torch.dtype = torch.float32,
                           device: Union[torch.device, str] = 'cpu') -> Tensor:
    assert dim % 2 == 0

    with torch.amp.autocast(device_type='cuda', enabled=False):
        pos = torch.arange(length, dtype=dtype, device=device)
        freqs = 1.0 / (theta**(torch.arange(0, dim, 2, dtype=dtype, device=device) / dim))
        freqs *= freq_scaling

        rot = torch.einsum('..., f -> ... f', pos, freqs)
        rot = torch.stack([torch.cos(rot), -torch.sin(rot), torch.sin(rot), torch.cos(rot)], dim=-1)
        rot = rearrange(rot, 'n d (i j) -> 1 n d i j', i=2, j=2)
        return rot


def apply_rope(x: Tensor, rot: Tensor) -> Tensor:
    # Ensure rot matches x's device and dtype for consistency
    rot = rot.to(device=x.device)
    with torch.amp.autocast(device_type='cuda', enabled=False):
        _x = x.float()
        _rot = rot.float() if rot.dtype != torch.float32 else rot
        _x = _x.view(*_x.shape[:-1], -1, 1, 2)
        x_out = _rot[..., 0] * _x[..., 0] + _rot[..., 1] * _x[..., 1]
        return x_out.reshape(*x.shape).to(dtype=x.dtype)