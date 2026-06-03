"""
Transformer layers for DFoT Audio model.
Migrated from X2Audio/megatron/model/mm/transformer_layers_new.py
Adapted for pure PyTorch without Megatron dependencies.
"""

from typing import Optional
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
try:
    from torch.nn.attention.flex_attention import flex_attention, create_block_mask
    HAS_FLEX_ATTENTION = True
except ImportError:
    HAS_FLEX_ATTENTION = False

from .rotary_embeddings import apply_rope
from .low_level import MLP, ChannelLastConv1d, ConvMLP, CausalChannelLastConv1d, CausalConvMLP


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization"""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)

    def forward(self, x):
        output = self._norm(x.float()).type_as(x)
        return output * self.weight


def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor):
    return x * (1 + scale) + shift


def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, block_mask=None):
    """
    q, k, v: [B, H, N, D]
    block_mask: BlockMask or None
    """
    # Ensure consistent dtype for q, k, v
    target_dtype = q.dtype
    k = k.to(target_dtype)
    v = v.to(target_dtype)

    if block_mask is not None and HAS_FLEX_ATTENTION:
        # flex_attention may produce float32 in backward, ensure output dtype
        with torch.autocast(device_type=q.device.type, dtype=target_dtype, enabled=True):
            out = flex_attention(query=q, key=k, value=v, block_mask=block_mask)
        out = out.to(target_dtype)  # Ensure output matches input dtype
    else:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        out = F.scaled_dot_product_attention(q, k, v)
    return rearrange(out, 'b h n d -> b n (h d)').contiguous().to(target_dtype)


def create_chunk_block_mask(B, H, Q_LEN, KV_LEN, id2chunk, device, q_start=0):
    """Creates a BlockMask for causal chunk-based attention."""
    if not HAS_FLEX_ATTENTION:
        return None
    if id2chunk.dim() == 1:
        id2chunk = id2chunk.unsqueeze(0).expand(B, -1)
    elif id2chunk.shape[0] == 1:
        id2chunk = id2chunk.expand(B, -1)

    B_id, L_orig = id2chunk.shape
    assert B_id == B, f"Batch size mismatch in id2chunk"

    def mask_fn(b, h, q_idx, kv_idx):
        q_abs = q_idx + q_start
        q_id = id2chunk[b, torch.clamp(q_abs, 0, L_orig - 1)]
        kv_id = id2chunk[b, torch.clamp(kv_idx, 0, L_orig - 1)]
        return (q_id >= kv_id) & (q_idx < Q_LEN) & (kv_idx < KV_LEN)

    return create_block_mask(mask_fn, B=B, H=H, Q_LEN=Q_LEN, KV_LEN=KV_LEN,
                             _compile=False, device=device)


def create_mask_with_padding_exclusion(B, H, Q_LEN, KV_LEN, joint_chunk_ids, device, q_start=0):
    """Creates a BlockMask for attention with padding exclusion."""
    if not HAS_FLEX_ATTENTION:
        return None
    if joint_chunk_ids.dim() == 1:
        id2chunk = joint_chunk_ids.unsqueeze(0).expand(B, -1)
    elif joint_chunk_ids.shape[0] == 1:
        id2chunk = joint_chunk_ids.expand(B, -1)
    else:
        id2chunk = joint_chunk_ids

    B_id, L_orig = id2chunk.shape
    assert B_id == B

    if id2chunk.dtype != torch.long:
        id2chunk = id2chunk.long()

    def mask_fn(b, h, q_idx, kv_idx):
        q_abs = q_idx + q_start
        q_id = id2chunk[b, torch.clamp(q_abs, 0, L_orig - 1)]
        kv_id = id2chunk[b, torch.clamp(kv_idx, 0, L_orig - 1)]
        return (q_id >= kv_id) & (kv_id > 0) & (q_idx < Q_LEN) & (kv_idx < KV_LEN)

    return create_block_mask(mask_fn, B=B, H=H, Q_LEN=Q_LEN, KV_LEN=KV_LEN,
                             _compile=False, device=device)


def build_dense_chunk_mask(id2chunk, Q_LEN, KV_LEN, device, dtype, q_start=0):
    """Dense additive attention mask from id2chunk — faster than flex_attention at moderate lengths."""
    if id2chunk.dim() == 1:
        id2chunk = id2chunk.unsqueeze(0)
    q_ids = id2chunk[:, q_start:q_start + Q_LEN]
    kv_ids = id2chunk[:, :KV_LEN]
    allow = (q_ids[:, :, None] >= kv_ids[:, None, :]) & (kv_ids[:, None, :] > 0)
    return torch.where(
        allow,
        torch.zeros((), device=device, dtype=dtype),
        torch.full((), -1e4, device=device, dtype=dtype),
    ).unsqueeze(1)


class SelfAttention(nn.Module):
    def __init__(self, dim: int, nheads: int):
        super().__init__()
        self.dim = dim
        self.nheads = nheads
        self.qkv = nn.Linear(dim, dim * 3, bias=True)
        self.q_norm = RMSNorm(dim // nheads)
        self.k_norm = RMSNorm(dim // nheads)
        self.split_into_heads = Rearrange('b n (h d j) -> b h n d j',
                                          h=nheads, d=dim // nheads, j=3)

    def pre_attention(self, x: torch.Tensor, rot: Optional[torch.Tensor]):
        qkv = self.qkv(x)
        q, k, v = self.split_into_heads(qkv).chunk(3, dim=-1)
        q = q.squeeze(-1)
        k = k.squeeze(-1)
        v = v.squeeze(-1)
        q = self.q_norm(q)
        k = self.k_norm(k)

        if rot is not None:
            q = apply_rope(q, rot)
            k = apply_rope(k, rot)
        return q, k, v

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.pre_attention(x)
        out = attention(q, k, v)
        return out


class CausalMMDitSingleBlock(nn.Module):
    def __init__(self, dim: int, nhead: int, mlp_ratio: float = 4.0,
                 pre_only: bool = False, kernel_size: int = 7,
                 use_flex_attention: bool = False):
        super().__init__()
        self.use_flex_attention = use_flex_attention and HAS_FLEX_ATTENTION
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = SelfAttention(dim, nhead)
        self.pre_only = pre_only

        if pre_only:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        else:
            if kernel_size == 1:
                self.linear1 = nn.Linear(dim, dim)
            else:
                self.linear1 = CausalChannelLastConv1d(dim, dim, kernel_size=kernel_size)
            self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)

            if kernel_size == 1:
                self.ffn = MLP(dim, int(dim * mlp_ratio))
            else:
                self.ffn = CausalConvMLP(dim, int(dim * mlp_ratio), kernel_size=kernel_size)

            self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True))

    def pre_attention(self, x: torch.Tensor, c: torch.Tensor, rot: Optional[torch.Tensor]):
        modulation = self.adaLN_modulation(c)
        if self.pre_only:
            shift_msa, scale_msa = modulation.chunk(2, dim=-1)
            gate_msa = shift_mlp = scale_mlp = gate_mlp = None
        else:
            shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = modulation.chunk(6, dim=-1)
        x = modulate(self.norm1(x), shift_msa, scale_msa)
        q, k, v = self.attn.pre_attention(x, rot)
        return (q, k, v), (gate_msa, shift_mlp, scale_mlp, gate_mlp)

    def post_attention(self, x: torch.Tensor, attn_out: torch.Tensor, c: tuple):
        if self.pre_only:
            return x
        gate_msa, shift_mlp, scale_mlp, gate_mlp = c
        x = x + self.linear1(attn_out) * gate_msa
        r = modulate(self.norm2(x), shift_mlp, scale_mlp)
        x = x + self.ffn(r) * gate_mlp
        return x

    def forward(self, x: torch.Tensor, cond: torch.Tensor, rot: Optional[torch.Tensor],
                kv_cache=None, current_start=0, current_end=0, id2chunk=None, block_mask=None):
        if kv_cache is None:
            return self.forward_train(x, cond, rot, id2chunk=id2chunk, block_mask=block_mask)
        else:
            return self.forward_inference(x, cond, rot, kv_cache, current_start, current_end, block_mask, id2chunk)

    def forward_train(self, x: torch.Tensor, cond: torch.Tensor, rot: Optional[torch.Tensor],
                      id2chunk=None, block_mask=None):
        B, L_latent, D = x.shape
        device = x.device
        x_qkv, x_conditions = self.pre_attention(x, cond, rot)
        H = x_qkv[0].shape[1]
        if self.use_flex_attention:
            if block_mask is None:
                block_mask = create_chunk_block_mask(B, H, L_latent, L_latent, id2chunk, device)
            attn_out = attention(*x_qkv, block_mask=block_mask)
        else:
            if block_mask is None:
                block_mask = build_dense_chunk_mask(id2chunk, L_latent, L_latent, device, x.dtype)
            out = F.scaled_dot_product_attention(x_qkv[0], x_qkv[1], x_qkv[2], attn_mask=block_mask)
            attn_out = out.transpose(1, 2).reshape(B, L_latent, D)
        x = self.post_attention(x, attn_out, x_conditions)
        return x, block_mask

    def forward_inference(self, x, cond, rot, kv_cache, current_start, current_end, block_mask, id2chunk):
        x_qkv, x_conditions = self.pre_attention(x, cond, rot)
        H = x_qkv[0].shape[1]
        B = x.shape[0]
        D = x.shape[2]
        device = x.device
        Q_LEN = current_end - current_start

        kv_cache["k"][:, :, current_start:current_end] = x_qkv[1]
        kv_cache["v"][:, :, current_start:current_end] = x_qkv[2]

        if self.use_flex_attention:
            if block_mask is None:
                block_mask = create_chunk_block_mask(B, H, Q_LEN, current_end,
                                                     id2chunk, device, q_start=current_start)
            attn_out = attention(x_qkv[0], kv_cache["k"][:, :, :current_end],
                                 kv_cache["v"][:, :, :current_end], block_mask=block_mask)
        else:
            if block_mask is None:
                block_mask = build_dense_chunk_mask(id2chunk, Q_LEN, current_end,
                                                    device, x.dtype, q_start=current_start)
            out = F.scaled_dot_product_attention(
                x_qkv[0], kv_cache["k"][:, :, :current_end],
                kv_cache["v"][:, :, :current_end], attn_mask=block_mask,
            )
            attn_out = out.transpose(1, 2).reshape(B, Q_LEN, D)

        x = self.post_attention(x, attn_out, x_conditions)
        return x, block_mask


class CausalTextConditionedBlock(nn.Module):
    def __init__(self, dim: int, nhead: int, mlp_ratio: float = 4.0,
                 pre_only: bool = False, kernel_size: int = 3):
        super().__init__()
        self.pre_only = pre_only
        self.latent_block = CausalMMDitSingleBlock(dim, nhead, mlp_ratio, pre_only=False, kernel_size=kernel_size)
        self.text_block = CausalMMDitSingleBlock(dim, nhead, mlp_ratio, pre_only=pre_only, kernel_size=1)

    def forward(self, latent, text_f, global_c, extended_c, latent_rot,
                kv_cache=None, current_start=0, current_end=0,
                text_lens=None, block_mask=None, id2chunk=None):
        if kv_cache is None:
            return self.forward_train(latent, text_f, global_c, extended_c, latent_rot,
                                      text_lens, block_mask, id2chunk)
        else:
            return self.forward_inference(latent, text_f, global_c, extended_c, latent_rot,
                                          kv_cache, current_start, current_end, text_lens, block_mask, id2chunk)

    def forward_train(self, latent, text_f, global_c, extended_c, latent_rot,
                      text_lens=None, block_mask=None, id2chunk=None):
        B, L_latent, D = latent.shape
        L_text_padded = text_f.shape[1]
        device = latent.device

        x_qkv, x_mod = self.latent_block.pre_attention(latent, extended_c, latent_rot)
        t_qkv, t_mod = self.text_block.pre_attention(text_f, global_c, rot=None)
        H = x_qkv[0].shape[1]

        joint_qkv = [torch.cat([t_qkv[i], x_qkv[i]], dim=2) for i in range(3)]
        total_len = L_text_padded + L_latent
        text_mask_bool = torch.arange(L_text_padded, device=device).expand(B, L_text_padded) < text_lens.unsqueeze(1)

        if block_mask is None:
            text_indices = torch.arange(L_text_padded, device=device).unsqueeze(0).expand(B, -1)
            text_mask = text_indices < text_lens.unsqueeze(-1)
            text_chunk_ids = torch.where(text_mask, torch.ones_like(text_indices), torch.zeros_like(text_indices))
            latent_chunk_ids = id2chunk + 1
            joint_chunk_ids = torch.cat([text_chunk_ids, latent_chunk_ids], dim=1)
            block_mask = create_mask_with_padding_exclusion(B, H, total_len, total_len,
                                                            joint_chunk_ids, device)

        attn_out = attention(*joint_qkv, block_mask=block_mask)
        t_attn_out = attn_out[:, :L_text_padded]
        x_attn_out = attn_out[:, L_text_padded:]

        latent = self.latent_block.post_attention(latent, x_attn_out, x_mod)
        if not self.pre_only:
            t_attn_out_masked = t_attn_out * text_mask_bool.unsqueeze(-1).to(t_attn_out.dtype)
            text_f_masked = text_f * text_mask_bool.unsqueeze(-1).to(text_f.dtype)
            text_f = self.text_block.post_attention(text_f_masked, t_attn_out_masked, t_mod)
            text_f = text_f * text_mask_bool.unsqueeze(-1).to(text_f.dtype)

        return latent, text_f, block_mask

    def forward_inference(self, latent, text_f, global_c, extended_c, latent_rot,
                          kv_cache, current_start, current_end, text_lens, block_mask, id2chunk):
        B, L_latent, D = latent.shape
        L_text_padded = text_f.shape[1]
        device = latent.device
        x_qkv, x_mod = self.latent_block.pre_attention(latent, extended_c, latent_rot)
        H = x_qkv[0].shape[1]
        text_mask_bool = torch.arange(L_text_padded, device=device).expand(B, L_text_padded) < text_lens.unsqueeze(1)

        if not kv_cache["is_init"]:
            assert current_start == 0
            t_qkv, t_mod = self.text_block.pre_attention(text_f, global_c, rot=None)
            joint_qkv = [torch.cat([t_qkv[i], x_qkv[i]], dim=2) for i in range(3)]
            kv_cache["k"][:, :, :L_text_padded + L_latent] = joint_qkv[1]
            kv_cache["v"][:, :, :L_text_padded + L_latent] = joint_qkv[2]
            kv_cache["is_init"] = True

            if block_mask is None:
                text_indices = torch.arange(L_text_padded, device=device).unsqueeze(0).expand(B, -1)
                text_mask = text_indices < text_lens.unsqueeze(-1)
                text_chunk_ids = torch.where(text_mask, torch.ones_like(text_indices), torch.zeros_like(text_indices))
                latent_chunk_ids = id2chunk + 1
                joint_chunk_ids = torch.cat([text_chunk_ids, latent_chunk_ids], dim=1)
                block_mask = create_mask_with_padding_exclusion(B, H, L_text_padded + L_latent,
                                                                 L_text_padded + L_latent, joint_chunk_ids, device)

            attn_out = attention(*joint_qkv, block_mask=block_mask)
            t_attn_out = attn_out[:, :L_text_padded]
            x_attn_out = attn_out[:, L_text_padded:]
            latent = self.latent_block.post_attention(latent, x_attn_out, x_mod)
            if not self.pre_only:
                t_attn_out_masked = t_attn_out * text_mask_bool.unsqueeze(-1).to(t_attn_out.dtype)
                text_f_masked = text_f * text_mask_bool.unsqueeze(-1).to(text_f.dtype)
                text_f = self.text_block.post_attention(text_f_masked, t_attn_out_masked, t_mod)
                text_f = text_f * text_mask_bool.unsqueeze(-1).to(text_f.dtype)
        else:
            if block_mask is None:
                text_indices = torch.arange(L_text_padded, device=device).unsqueeze(0).expand(B, -1)
                text_mask = text_indices < text_lens.unsqueeze(-1)
                text_chunk_ids = torch.where(text_mask, torch.ones_like(text_indices), torch.zeros_like(text_indices))
                latent_chunk_ids = id2chunk + 1
                joint_chunk_ids = torch.cat([text_chunk_ids, latent_chunk_ids], dim=1)
                Q_LEN_current = current_end - current_start
                KV_LEN_current = L_text_padded + current_end
                block_mask = create_mask_with_padding_exclusion(B, H, Q_LEN_current, KV_LEN_current,
                                                                joint_chunk_ids, device, q_start=L_text_padded + current_start)

            kv_cache["k"][:, :, L_text_padded + current_start:L_text_padded + current_end] = x_qkv[1]
            kv_cache["v"][:, :, L_text_padded + current_start:L_text_padded + current_end] = x_qkv[2]
            attn_out = attention(x_qkv[0], kv_cache["k"][:, :, :L_text_padded + current_end],
                                 kv_cache["v"][:, :, :L_text_padded + current_end], block_mask=block_mask)
            latent = self.latent_block.post_attention(latent, attn_out, x_mod)

        return latent, text_f, block_mask


class CausalFinalBlock(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.conv = CausalChannelLastConv1d(dim, out_dim, kernel_size=7)

    def forward(self, latent, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        latent = modulate(self.norm(latent), shift, scale)
        latent = self.conv(latent)
        return latent


class LinearFinalBlock(nn.Module):
    def __init__(self, dim, out_dim):
        super().__init__()
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(dim, 2 * dim, bias=True))
        self.norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.conv = nn.Linear(dim, out_dim, bias=True)

    def forward(self, latent, c):
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=-1)
        latent = modulate(self.norm(latent), shift, scale)
        latent = self.conv(latent)
        return latent