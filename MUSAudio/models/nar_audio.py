"""
Non-Autoregressive Audio Generation Model.
Simple flow matching without chunk-based causal attention.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, List
from dataclasses import dataclass

from .transformer_layers import (
    CausalMMDitSingleBlock, CausalTextConditionedBlock,
    CausalFinalBlock, RMSNorm
)
from .embeddings import TimestepEmbedder
from .low_level import MLP, ChannelLastConv1d, ConvMLP
from .rotary_embeddings import compute_rope_rotations


@dataclass
class PreprocessedConditions:
    text_f: torch.Tensor
    text_f_c: torch.Tensor
    text_lens: torch.Tensor


class NARAudio(nn.Module):
    """
    Non-Autoregressive Audio Generation Model.

    Key differences from DFoT:
    - No chunk-based causal attention (bidirectional attention within valid region)
    - No EOC prediction
    - Simple flow matching with sequence mask
    """

    def __init__(
        self,
        latent_dim: int,
        text_dim: int,
        hidden_dim: int,
        depth: int,
        fused_depth: int,
        num_heads: int,
        latent_seq_len: int,
        text_seq_len: int = 350,
        mlp_ratio: float = 4.0,
        empty_string_feat: Optional[torch.Tensor] = None,
        use_repa: bool = False,
        zs_dim: int = 2048,
    ):
        super().__init__()

        self.latent_dim = latent_dim
        self._latent_seq_len = latent_seq_len
        self._text_seq_len = text_seq_len
        self.hidden_dim = hidden_dim
        self.num_heads = num_heads
        self.joint_depth = depth - fused_depth
        self.use_repa = use_repa

        # Input projections
        self.audio_input_proj = nn.Sequential(
            ChannelLastConv1d(latent_dim, hidden_dim, padding=3, kernel_size=7),
            nn.SELU(),
            ConvMLP(hidden_dim, hidden_dim * 4, padding=3, kernel_size=7),
        )
        self.text_input_proj = nn.Sequential(
            nn.Linear(text_dim, hidden_dim, bias=True),
            MLP(hidden_dim, hidden_dim * 4),
        )

        # Conditional projections
        self.text_cond_proj = nn.Linear(hidden_dim, hidden_dim, bias=True)
        self.global_cond_mlp = MLP(hidden_dim, hidden_dim * 4)

        # Timestep embedding
        self.t_embed = TimestepEmbedder(hidden_dim, frequency_embedding_size=hidden_dim, max_period=1)

        # Joint blocks (text + latent cross attention)
        self.joint_blocks = nn.ModuleList([
            CausalTextConditionedBlock(
                hidden_dim, num_heads, mlp_ratio=mlp_ratio,
                pre_only=(i == depth - fused_depth - 1),
                kernel_size=3
            )
            for i in range(depth - fused_depth)
        ])

        # Fused blocks (latent only)
        self.fused_blocks = nn.ModuleList([
            CausalMMDitSingleBlock(hidden_dim, num_heads, mlp_ratio=mlp_ratio, kernel_size=3)
            for _ in range(fused_depth)
        ])

        # Final layer
        self.final_layer = CausalFinalBlock(hidden_dim, latent_dim)

        # Empty string feature for CFG
        if empty_string_feat is None:
            empty_string_feat = torch.zeros((text_seq_len, text_dim))
        self.register_buffer('empty_string_feat', empty_string_feat, persistent=False)

        # REPA projection
        if use_repa:
            self.zs_proj = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim // 4),
                nn.SiLU(),
                nn.Linear(hidden_dim // 4, zs_dim)
            )

        # Initialize rotations
        self.initialize_rotations()

        # Weight init
        self.apply(self._basic_init)
        self._zero_init_layers()

    def _basic_init(self, module):
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.constant_(module.bias, 0)

    def _zero_init_layers(self):
        # Zero-out adaLN modulation layers
        for block in self.joint_blocks:
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.latent_block.adaLN_modulation[-1].bias, 0)
            if not block.pre_only:
                nn.init.constant_(block.text_block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.text_block.adaLN_modulation[-1].bias, 0)
        for block in self.fused_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out final layer
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)

    def initialize_rotations(self):
        # Create rotations with float32 for numerical stability
        latent_rot = compute_rope_rotations(
            self._latent_seq_len,
            self.hidden_dim // self.num_heads,
            10000,
            freq_scaling=1.0,
            dtype=torch.float32,
            device='cpu'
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

    def preprocess_conditions(self, text_f: torch.Tensor, text_lens: torch.Tensor) -> PreprocessedConditions:
        """Process text features and compute pooled condition."""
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

    def get_empty_text_features(self, bs: int, seq_len: int, dtype: Optional[torch.dtype] = None) -> torch.Tensor:
        """Get raw empty text features for CFG (text_dim, not projected)."""
        feat = self.empty_string_feat[:seq_len].unsqueeze(0).expand(bs, -1, -1)
        if dtype is not None and feat.dtype != dtype:
            feat = feat.to(dtype)
        return feat

    def forward(
        self,
        latent: torch.Tensor,
        text_f: torch.Tensor,
        t: torch.Tensor,
        text_lens: torch.Tensor,
        id2chunk: Optional[torch.Tensor] = None,
        return_zs: bool = False,
    ) -> torch.Tensor:
        """
        Forward pass for NAR model.

        Args:
            latent: [B, L, D_latent] - noisy latent
            text_f: [B, L_text, D_text] - text features
            t: [B, L] or [B, 1] - timestep
            text_lens: [B] - valid text length
            id2chunk: [B, L] - chunk IDs (1 for valid, 2 for padding)
            return_zs: whether to return intermediate features for REPA

        Returns:
            flow: [B, L, D_latent] - predicted velocity
            zs: intermediate features (if return_zs=True)
        """
        conditions = self.preprocess_conditions(text_f, text_lens)
        return self.predict_flow(latent, t, conditions, text_lens, id2chunk, return_zs)

    def predict_flow(
        self,
        latent: torch.Tensor,
        t: torch.Tensor,
        conditions: PreprocessedConditions,
        text_lens: torch.Tensor,
        id2chunk: Optional[torch.Tensor] = None,
        return_zs: bool = False,
    ) -> torch.Tensor:
        """Predict flow velocity."""
        text_f = conditions.text_f
        text_f_c = conditions.text_f_c

        latent = self.audio_input_proj(latent)

        global_c = self.global_cond_mlp(text_f_c).unsqueeze(1)
        t_emb = self.t_embed(t)
        extended_c = t_emb + global_c

        # Get latent rotations for current sequence length, ensure correct device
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

        zs = None
        block_mask = None

        # Joint blocks
        for block_id, block in enumerate(self.joint_blocks):
            latent, text_f, block_mask = block(
                latent, text_f, global_c, extended_c, latent_rot,
                text_lens=text_lens, id2chunk=id2chunk, block_mask=block_mask
            )
            if return_zs and block_id == 3:
                zs = self.zs_proj(latent)

        block_mask = None

        # Fused blocks
        for block in self.fused_blocks:
            latent, block_mask = block(
                latent, extended_c, latent_rot,
                id2chunk=id2chunk, block_mask=block_mask
            )

        # Final layer
        flow = self.final_layer(latent, global_c)

        if return_zs:
            return flow, zs
        return flow

    @property
    def latent_seq_len(self) -> int:
        return self._latent_seq_len


def get_nar_id2chunk(
    B: int,
    L: int,
    seq_len: Optional[List[int]] = None,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Generate simple chunk IDs for NAR model.
    1 for valid positions, 2 for padding.

    Args:
        B: Batch size
        L: Maximum sequence length
        seq_len: Actual sequence lengths
        device: Device

    Returns:
        id2chunk: [B, L] tensor with 1 (valid) and 2 (padding)
    """
    if seq_len is None:
        seq_len = [L] * B

    id2chunk = torch.zeros(B, L, dtype=torch.long, device=device)

    for b in range(B):
        actual_len = seq_len[b]
        if actual_len <= 0:
            continue
        id2chunk[b, :actual_len] = 1
        if actual_len < L:
            id2chunk[b, actual_len:] = 2

    return id2chunk


def sample_2d_vectorized(
    x: torch.Tensor,
    id2chunk: torch.Tensor,
    m: float = 0.0,
    s: float = 1.0,
) -> torch.Tensor:
    """
    Sample timestep for each chunk, shared within each chunk.

    Args:
        x: [B, T, D]
        id2chunk: [B, T], chunk IDs
        m, s: mean and std for log-normal sampling

    Returns:
        t: [B, T], same value within each chunk after sigmoid
    """
    B, T, D = x.shape
    device = x.device
    dtype = x.dtype
    timesteps = torch.zeros(B, T, device=device, dtype=dtype)

    for b in range(B):
        ids = id2chunk[b]
        unique_ids, inverse_indices = ids.unique(return_inverse=True)
        num_chunks = len(unique_ids)

        # Sample random values for each chunk
        rand_times = torch.randn(num_chunks, device=device, dtype=dtype) * s + m
        sigmoid_times = torch.sigmoid(rand_times)

        # Assign same timestep to all positions in same chunk
        timesteps[b] = sigmoid_times[inverse_indices]

    return timesteps