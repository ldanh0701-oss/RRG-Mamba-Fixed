import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False


class MambaIR(nn.Module):
    """Residual State Space Block cho nhánh ViT trong visual_extractor.py."""
    def __init__(self, dim=768, d_state=16, expand=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        if HAS_MAMBA:
            self.ssm = Mamba(d_model=dim, d_state=d_state, d_conv=4, expand=expand)
        else:
            self.ssm = nn.GRU(dim, dim, batch_first=True)
        self.conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, dim),
        )
        self.scale = nn.Parameter(torch.ones(1) * 0.1)

    def forward(self, x, x_size=None):
        # x: (B, L, C)
        h = self.norm1(x)
        y = self.ssm(h) if HAS_MAMBA else self.ssm(h)[0]
        y = y + self.conv(y.transpose(1, 2)).transpose(1, 2)
        x = x + self.scale * y
        x = x + self.scale * self.ffn(self.norm2(x))
        return x