"""
Basic modules for DFoT Audio model.
Migrated from X2Audio/megatron/model/mm/low_level.py
"""

import torch
from torch import nn
from torch.nn import functional as F


class ChannelLastConv1d(nn.Conv1d):
    """Conv1d that accepts channel-last input (B, L, C)"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.permute(0, 2, 1)
        x = super().forward(x)
        x = x.permute(0, 2, 1)
        return x


class CausalChannelLastConv1d(nn.Conv1d):
    """
    Causal Conv1d that accepts channel-last input (B, L, C).
    Implements causal convolution by padding on the left side only.
    """

    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 kernel_size: int,
                 stride: int = 1,
                 dilation: int = 1,
                 groups: int = 1,
                 bias: bool = True,
                 padding_mode: str = 'zeros'):
        self.total_padding = (kernel_size - 1) * dilation
        super().__init__(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=self.total_padding,
            dilation=dilation,
            groups=groups,
            bias=bias,
            padding_mode=padding_mode
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_permuted = x.permute(0, 2, 1)
        out_permuted = super().forward(x_permuted)
        if self.total_padding > 0:
            out_causal = out_permuted[..., :-self.total_padding]
        else:
            out_causal = out_permuted
        out = out_causal.permute(0, 2, 1)
        return out


class MLP(nn.Module):
    """SwiGLU-style MLP"""

    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 256):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class ConvMLP(nn.Module):
    """SwiGLU-style MLP with Conv1d"""

    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 256,
                 kernel_size: int = 3, padding: int = 1):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = ChannelLastConv1d(dim, hidden_dim, bias=False,
                                    kernel_size=kernel_size, padding=padding)
        self.w2 = ChannelLastConv1d(hidden_dim, dim, bias=False,
                                    kernel_size=kernel_size, padding=padding)
        self.w3 = ChannelLastConv1d(dim, hidden_dim, bias=False,
                                    kernel_size=kernel_size, padding=padding)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class CausalConvMLP(nn.Module):
    """SwiGLU-style MLP with Causal Conv1d"""

    def __init__(self, dim: int, hidden_dim: int, multiple_of: int = 256,
                 kernel_size: int = 3, dilation: int = 1):
        super().__init__()
        hidden_dim = int(2 * hidden_dim / 3)
        hidden_dim = multiple_of * ((hidden_dim + multiple_of - 1) // multiple_of)
        self.w1 = CausalChannelLastConv1d(dim, hidden_dim, bias=False,
                                          kernel_size=kernel_size, dilation=dilation)
        self.w2 = CausalChannelLastConv1d(hidden_dim, dim, bias=False,
                                          kernel_size=kernel_size, dilation=dilation)
        self.w3 = CausalChannelLastConv1d(dim, hidden_dim, bias=False,
                                          kernel_size=kernel_size, dilation=dilation)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))