"""
DFoT Audio model for Text-to-Audio Generation.
Migrated from X2Audio/megatron/model/dfot_audio.py
Adapted for pure PyTorch without Megatron dependencies.
"""

import os
import math
from dataclasses import dataclass
from typing import Optional, List

import torch
from torch import nn
import torch.nn.functional as F

from .embeddings import TimestepEmbedder
from .low_level import MLP, CausalChannelLastConv1d, CausalConvMLP
from .transformer_layers import (
    CausalFinalBlock, CausalMMDitSingleBlock,
    CausalTextConditionedBlock, LinearFinalBlock
)
from .rotary_embeddings import compute_rope_rotations


@dataclass
class PreprocessedConditions:
    text_f: torch.Tensor
    text_f_c: torch.Tensor
    text_lens: torch.Tensor


class DFoTAudio(nn.Module):
    """
    Diffusion Flow Transformer for Audio Generation.

    A flow-matching based text-to-audio generation model that supports:
    - T5 or Qwen text encoder for conditioning
    - Causal attention with chunk-based streaming generation
    - REPA loss for feature alignment (optional)
    - End-of-chunk (EOC) prediction for streaming
    """

    def __init__(self,
                 latent_dim: int = 64,
                 text_dim: int = 1024,
                 hidden_dim: int = 512,
                 depth: int = 18,
                 fused_depth: int = 12,
                 num_heads: int = 16,
                 mlp_ratio: float = 4.0,
                 latent_seq_len: int = 200,
                 text_seq_len: int = 350,
                 chunk_size: int = 8,
                 v2: bool = False,
                 use_repa: bool = False,
                 zs_dim: int = 2048,
                 empty_string_feat: Optional[torch.Tensor] = None):
        super().__init__()

        self.v2 = v2
        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.depth = depth
        self.fused_depth = fused_depth
        self.joint_depth = depth - fused_depth
        self.chunk_size = chunk_size
        self.use_repa = use_repa

        # === Input Projections ===
        if v2:
            self.audio_input_proj = nn.Sequential(
                nn.Linear(latent_dim, hidden_dim, bias=True),
                nn.SiLU(),
                MLP(hidden_dim, hidden_dim * 4),
            )
            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim, bias=True),
                nn.SiLU(),
                MLP(hidden_dim, hidden_dim * 4),
            )
            kernel_size = 1
        else:
            self.audio_input_proj = nn.Sequential(
                CausalChannelLastConv1d(latent_dim, hidden_dim, kernel_size=7),
                nn.SELU(),
                CausalConvMLP(hidden_dim, hidden_dim * 4, kernel_size=7),
            )
            self.text_input_proj = nn.Sequential(
                nn.Linear(text_dim, hidden_dim, bias=True),
                MLP(hidden_dim, hidden_dim * 4),
            )
            kernel_size = 3

        # Conditional projections
        self.text_cond_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.global_cond_mlp = MLP(hidden_dim, hidden_dim * 4)

        # Timestep embedding
        self.t_embed = TimestepEmbedder(hidden_dim, frequency_embedding_size=hidden_dim, max_period=1)

        # Joint Blocks
        self.joint_blocks = nn.ModuleList([
            CausalTextConditionedBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio,
                                       pre_only=(i == depth - fused_depth - 1),
                                       kernel_size=kernel_size)
            for i in range(depth - fused_depth)
        ])

        # Fused Blocks
        self.fused_blocks = nn.ModuleList([
            CausalMMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=kernel_size)
            for _ in range(fused_depth)
        ])

        # EOC prediction head
        self.eoc_prediction_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.SiLU(),
            nn.Linear(hidden_dim // 4, 1)
        )

        # REPA projection (optional)
        if use_repa:
            self.zs_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, zs_dim)
            )

        # Final layer
        if v2:
            self.final_layer = LinearFinalBlock(hidden_dim, latent_dim)
        else:
            self.final_layer = CausalFinalBlock(hidden_dim, latent_dim)

        # Empty string feature for CFG
        if empty_string_feat is None:
            empty_string_feat = torch.zeros((text_seq_len, text_dim))
        self.register_buffer('empty_string_feat', empty_string_feat, persistent=False)

        # Rotary embeddings
        self.initialize_rotations()

        # Weight initialization
        self.apply(self._basic_init)
        self._zero_init_layers()

    def initialize_rotations(self):
        base_freq = 1.0
        # Create rotations with float32 for numerical stability
        latent_rot = compute_rope_rotations(
            self._latent_seq_len,
            self.hidden_dim // self.num_heads,
            10000,
            freq_scaling=base_freq,
            dtype=torch.float32,
            device=self.device if hasattr(self, 'device') else 'cpu'
        )
        self.register_buffer('latent_rot', latent_rot, persistent=False)

    def to(self, *args, **kwargs):
        """Override to() to ensure buffers are converted along with parameters."""
        super().to(*args, **kwargs)
        # Convert buffers to match parameter dtype if needed
        if len(args) > 1 and isinstance(args[1], torch.dtype):
            target_dtype = args[1]
        elif 'dtype' in kwargs:
            target_dtype = kwargs['dtype']
        else:
            target_dtype = None

        if target_dtype is not None:
            if hasattr(self, 'latent_rot') and self.latent_rot.dtype != target_dtype:
                self.latent_rot = self.latent_rot.to(target_dtype)
            if hasattr(self, 'empty_string_feat') and self.empty_string_feat.dtype != target_dtype:
                self.empty_string_feat = self.empty_string_feat.to(target_dtype)
        return self

    def update_seq_lengths(self, latent_seq_len: int):
        self._latent_seq_len = latent_seq_len
        self.initialize_rotations()

    def _basic_init(self, module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _zero_init_layers(self):
        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.conv.weight, 0)
        nn.init.constant_(self.final_layer.conv.bias, 0)

    @property
    def device(self):
        return next(self.parameters()).device

    def preprocess_conditions(self, text_f: torch.Tensor, text_lens: torch.Tensor) -> PreprocessedConditions:
        bs, seq_len, _ = text_f.shape
        text_f = self.text_input_proj(text_f)
        device = text_f.device
        mask = torch.arange(seq_len, device=device).expand(bs, seq_len) < text_lens.unsqueeze(1)
        mask_float = mask.unsqueeze(-1).to(text_f.dtype)
        sum_feat = torch.sum(text_f * mask_float, dim=1)
        clamped_lens = text_lens.clamp(min=1).unsqueeze(-1).to(text_f.dtype)
        masked_mean_feat = sum_feat / clamped_lens
        text_f_c = self.text_cond_proj(masked_mean_feat)
        return PreprocessedConditions(text_f=text_f, text_f_c=text_f_c, text_lens=text_lens)

    def predict_eoc(self, latent_h: torch.Tensor, id2chunk: torch.Tensor) -> torch.Tensor:
        B, L, H = latent_h.shape
        device = latent_h.device
        dtype = latent_h.dtype
        id2chunk = id2chunk - id2chunk.min().item() + 1

        max_chunk_in_batch = id2chunk.max().item()
        attn = torch.ones(B, L, dtype=dtype, device=device)

        denom = id2chunk.new_zeros(B, max_chunk_in_batch + 1, dtype=dtype).scatter_add_(
            dim=1, index=id2chunk, src=attn
        )[:, 1:]
        frame2chunk = id2chunk.unsqueeze(-1).repeat(1, 1, H)
        chunk_aggregate = frame2chunk.new_zeros(B, max_chunk_in_batch + 1, H, dtype=dtype).scatter_add_(
            dim=1, index=frame2chunk, src=latent_h
        )[:, 1:]
        chunk_aggregate = chunk_aggregate / (denom.unsqueeze(-1) + 1e-5)
        eoc_logits = self.eoc_prediction_head(chunk_aggregate).squeeze(-1)
        return eoc_logits

    def predict_flow(self, latent: torch.Tensor, t: torch.Tensor, conditions: PreprocessedConditions,
                     text_lens, id2chunk, return_zs=False) -> torch.Tensor:
        text_f = conditions.text_f
        text_f_c = conditions.text_f_c
        latent = self.audio_input_proj(latent)
        global_c = self.global_cond_mlp(text_f_c).unsqueeze(1)
        t_emb = self.t_embed(t)
        extended_c = t_emb + global_c
        block_mask = None
        zs = None

        # Get latent_rot with correct dtype for current latent
        T = latent.shape[1]
        rot_len = self.latent_rot.shape[1]
        if T <= rot_len:
            latent_rot = self.latent_rot[:, :T].to(device=latent.device)
        else:
            # Compute extra rotations on-the-fly for longer sequences
            extra_rot = compute_rope_rotations(
                T - rot_len,
                self.hidden_dim // self.num_heads,
                10000,
                freq_scaling=1.0,
                dtype=torch.float32,
                device=latent.device,
            )
            base_rot = self.latent_rot.to(device=latent.device, dtype=torch.float32)
            latent_rot = torch.cat([base_rot, extra_rot], dim=1)

        for block_id, block in enumerate(self.joint_blocks):
            latent, text_f, block_mask = block(
                latent, text_f, global_c, extended_c,
                latent_rot,
                text_lens=text_lens, block_mask=block_mask, id2chunk=id2chunk
            )
            if return_zs and block_id == 3 and self.use_repa:
                zs = self.zs_proj(latent)

        block_mask = None
        for block in self.fused_blocks:
            latent, block_mask = block(
                latent, extended_c, latent_rot,
                block_mask=block_mask, id2chunk=id2chunk
            )

        eoc_logits = self.predict_eoc(latent, id2chunk)
        flow = self.final_layer(latent, global_c)

        if return_zs:
            return flow, eoc_logits, zs
        return flow, eoc_logits

    def predict_flow_inference(self, latent: torch.Tensor, t: torch.Tensor,
                               conditions: PreprocessedConditions, text_lens, id2chunk,
                               kv_cache, current_start=0, current_end=0):
        text_f = conditions.text_f
        text_f_c = conditions.text_f_c
        latent = self.audio_input_proj(latent)
        global_c = self.global_cond_mlp(text_f_c).unsqueeze(1)
        t_emb = self.t_embed(t)
        extended_c = t_emb + global_c
        block_mask = None

        # Get latent_rot with correct dtype and device for current latent
        rot_len = self.latent_rot.shape[1]
        if current_end <= rot_len:
            latent_rot = self.latent_rot[:, current_start:current_end].to(device=latent.device)
        else:
            # Compute extra rotations on-the-fly for longer sequences
            needed_len = current_end - current_start
            if current_start >= rot_len:
                # Entire segment is beyond precomputed rotations
                latent_rot = compute_rope_rotations(
                    needed_len,
                    self.hidden_dim // self.num_heads,
                    10000,
                    freq_scaling=1.0,
                    dtype=torch.float32,
                    device=latent.device,
                )
            else:
                # Partial overlap: concat base + extra
                extra_rot = compute_rope_rotations(
                    current_end - rot_len,
                    self.hidden_dim // self.num_heads,
                    10000,
                    freq_scaling=1.0,
                    dtype=torch.float32,
                    device=latent.device,
                )
                base_rot = self.latent_rot[:, current_start:].to(device=latent.device, dtype=torch.float32)
                latent_rot = torch.cat([base_rot, extra_rot], dim=1)

        for idx, block in enumerate(self.joint_blocks):
            latent, text_f, block_mask = block(
                latent, text_f, global_c, extended_c,
                latent_rot, kv_cache[idx],
                current_start=current_start, current_end=current_end,
                text_lens=text_lens, block_mask=block_mask, id2chunk=id2chunk
            )

        block_mask = None
        for idx, block in enumerate(self.fused_blocks):
            latent, block_mask = block(
                latent, extended_c, latent_rot,
                kv_cache[idx + self.joint_depth],
                current_start=current_start, current_end=current_end,
                block_mask=block_mask, id2chunk=id2chunk
            )

        eoc_logits = self.predict_eoc(latent, id2chunk[:, current_start:current_end])
        flow = self.final_layer(latent, global_c)
        return flow, eoc_logits

    def forward(self, latent: torch.Tensor, text_f: torch.Tensor, t: torch.Tensor,
                text_lens, id2chunk, kv_cache=None, current_start=0, current_end=0,
                return_zs=False):
        conditions = self.preprocess_conditions(text_f, text_lens)
        if kv_cache is None:
            if return_zs and self.use_repa:
                flow, eoc_logits, zs = self.predict_flow(latent, t, conditions, text_lens, id2chunk, return_zs)
                return flow, eoc_logits, zs
            else:
                flow, eoc_logits = self.predict_flow(latent, t, conditions, text_lens, id2chunk, return_zs)
                return flow, eoc_logits
        else:
            flow, eoc_logits = self.predict_flow_inference(
                latent, t, conditions, text_lens, id2chunk, kv_cache, current_start, current_end
            )
            return flow, eoc_logits

    def get_empty_string_sequence(self, bs: int, seq_len: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Get raw empty string features for CFG, optionally converting to target dtype."""
        # Return raw 1024-dim features, not projected
        feat = self.empty_string_feat[:seq_len].unsqueeze(0).expand(bs, -1, -1)
        if dtype is not None and feat.dtype != dtype:
            feat = feat.to(dtype)
        return feat

    def get_empty_text_features(self, bs: int, seq_len: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Get raw empty text features for CFG (1024-dim, not projected)."""
        feat = self.empty_string_feat[:seq_len].unsqueeze(0).expand(bs, -1, -1)
        if dtype is not None and feat.dtype != dtype:
            feat = feat.to(dtype)
        return feat

    def get_empty_conditions(self, bs: int, text_lens: torch.Tensor) -> PreprocessedConditions:
        """Get preprocessed conditions for empty text (used for CFG in streaming inference)."""
        seq_len = text_lens.max().item()
        dtype = next(self.parameters()).dtype
        device = self.device

        empty_text_f = self.empty_string_feat[:seq_len].unsqueeze(0).expand(bs, -1, -1).to(dtype)
        empty_text_f = self.text_input_proj(empty_text_f)

        # Compute masked mean for conditioning
        mask = torch.arange(seq_len, device=device).expand(bs, seq_len) < text_lens.unsqueeze(1)
        mask_float = mask.unsqueeze(-1).to(dtype)
        sum_feat = torch.sum(empty_text_f * mask_float, dim=1)
        clamped_lens = text_lens.clamp(min=1).unsqueeze(-1).to(dtype)
        masked_mean_feat = sum_feat / clamped_lens
        empty_text_f_c = self.text_cond_proj(masked_mean_feat)

        return PreprocessedConditions(text_f=empty_text_f, text_f_c=empty_text_f_c, text_lens=text_lens)

    def ode_wrapper_cache(self, t, latent, st, ed, conditions, text_lens, id2chunk, kv_cache):
        """Wrapper for cached inference initialization."""
        t = t * torch.ones(len(latent), 1, device=latent.device, dtype=latent.dtype)
        return self.predict_flow_inference(latent, t, conditions, text_lens, id2chunk, kv_cache, st, ed)

    def ode_wrapper_flush_cache(self, t, latent, st, ed, conditions, text_lens, id2chunk, kv_cache):
        """Wrapper for cached inference during sampling."""
        return self.predict_flow_inference(latent, t, conditions, text_lens, id2chunk, kv_cache, st, ed)

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len


def get_id2chunk_offset(B: int, L: int, chunk_size: int,
                        seq_len: Optional[List[int]] = None,
                        device: Optional[torch.device] = None,
                        offset_list: Optional[List[int]] = None) -> torch.Tensor:
    """
    Generate chunk ID mapping for each frame position.

    Args:
        B: Batch size
        L: Maximum sequence length
        chunk_size: Size of each chunk
        seq_len: Actual sequence lengths for each batch item
        device: Device for tensor creation
        offset_list: Offset for first chunk (usually 0)

    Returns:
        id2chunk: [B, L] tensor with chunk IDs for each position
    """
    if offset_list is None:
        offset_list = [0] * B
    assert len(offset_list) == B

    if seq_len is None:
        seq_len = [L] * B

    id2chunk = torch.zeros(B, L, dtype=torch.long, device=device)

    for b in range(B):
        actual_len = seq_len[b]
        if actual_len <= 0:
            continue

        first_chunk_len = offset_list[b]
        start = 0
        chunk_id = 1

        if first_chunk_len > 0:
            end = min(start + first_chunk_len, actual_len)
            id2chunk[b, start:end] = chunk_id
            start = end
            chunk_id += 1

        while start < actual_len:
            end = min(start + chunk_size, actual_len)
            id2chunk[b, start:end] = chunk_id
            start = end
            chunk_id += 1

        if start <= L:
            id2chunk[b, start:L] = chunk_id

    return id2chunk


def initialize_kv_cache(batch_size: int, depth: int, num_heads: int,
                        hidden_dim: int, dtype, device, max_len: int = 2048):
    """Initialize KV cache for inference."""
    kv_cache = []
    head_dim = hidden_dim // num_heads
    for _ in range(depth):
        kv_cache.append({
            "k": torch.zeros([batch_size, num_heads, max_len, head_dim], dtype=dtype, device=device),
            "v": torch.zeros([batch_size, num_heads, max_len, head_dim], dtype=dtype, device=device),
            "is_init": False,
        })
    return kv_cache