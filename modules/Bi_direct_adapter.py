import math
import torch
import torch.nn as nn


class Bi_direct_adapter(nn.Module):
    """
    Bi-directional Adapter (dựa trên BAT):
    - `dim=8` là bottleneck rank (r=8), chiều đặc trưng token của Decoder là `d_model=512`.
    - Cộng residual `x + scale * out` bên trong forward để tránh triệt tiêu feature về 0.
    """
    def __init__(self, dim=8, d_model=512, xavier_init=False, dropout=0.1):
        super().__init__()
        self.adapter_down = nn.Linear(d_model, dim)
        self.act = nn.GELU()
        self.bi_conv = nn.Conv1d(dim, dim, kernel_size=3, padding=1, groups=dim)
        self.rev_gate = nn.Linear(dim, dim)
        self.adapter_up = nn.Linear(dim, d_model)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.ones(1) * 0.1)

        if xavier_init:
            nn.init.xavier_uniform_(self.adapter_down.weight)
        else:
            nn.init.kaiming_uniform_(self.adapter_down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.adapter_down.bias)
        nn.init.normal_(self.adapter_up.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.adapter_up.bias)

    def forward(self, x):
        # x: (B, T, d_model)
        h = self.act(self.adapter_down(x))
        h_fwd = self.bi_conv(h.transpose(1, 2)).transpose(1, 2)
        h_bwd = torch.flip(
            self.bi_conv(torch.flip(h, dims=[1]).transpose(1, 2)).transpose(1, 2),
            dims=[1],
        )
        gate = torch.sigmoid(self.rev_gate(h_fwd + h_bwd))
        h_bi = gate * h_fwd + (1.0 - gate) * h_bwd
        out = self.adapter_up(self.dropout(self.act(h_bi)))
        return x + self.scale * out