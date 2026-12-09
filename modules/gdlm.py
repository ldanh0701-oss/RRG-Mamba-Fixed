import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    HAS_MAMBA = True
except ImportError:
    HAS_MAMBA = False


class DynamicPositionBias(nn.Module):
    """Dynamic Position Bias (DPB - Eq. 7) sinh bias không gian theo tọa độ 2D chuẩn hóa."""
    def __init__(self, dim):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2, dim // 2),
            nn.LayerNorm(dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
        )

    def forward(self, x):
        # x: (B, C, H, W)
        B, C, H, W = x.shape
        gy = torch.linspace(-1.0, 1.0, H, device=x.device, dtype=x.dtype)
        gx = torch.linspace(-1.0, 1.0, W, device=x.device, dtype=x.dtype)
        mesh_y, mesh_x = torch.meshgrid(gy, gx, indexing='ij')
        coords = torch.stack([mesh_y, mesh_x], dim=-1).view(1, H * W, 2)  # (1, L, 2)
        bias = self.mlp(coords).transpose(1, 2).view(1, C, H, W)
        return x + bias


class RoPE2D(nn.Module):
    """2D Rotary Position Encoding (Eq. 10) tách riêng trục Y và trục X."""
    def __init__(self, dim, base=10000.0):
        super().__init__()
        assert dim % 4 == 0, "Channel dim phải chia hết cho 4 để dùng 2D RoPE"
        self.dim = dim
        half_dim = dim // 2
        inv_freq = 1.0 / (base ** (torch.arange(0, half_dim, 2).float() / half_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _apply_1d(self, x, pos):
        freqs = torch.einsum("i,j->ij", pos, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().unsqueeze(0)
        sin = emb.sin().unsqueeze(0)
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
        return x * cos + torch.cat((-x2, x1), dim=-1) * sin

    def forward(self, x_seq, H, W, mode=0):
        # x_seq: (B, H*W, C)
        device, dtype = x_seq.device, self.inv_freq.dtype
        ys = torch.arange(H, device=device, dtype=dtype)
        xs = torch.arange(W, device=device, dtype=dtype)
        grid_y, grid_x = torch.meshgrid(ys, xs, indexing='ij')

        if mode == 1:      # reverse row-major
            grid_y, grid_x = grid_y.flatten().flip(0), grid_x.flatten().flip(0)
        elif mode == 2:    # col-major
            grid_y, grid_x = grid_y.t().flatten(), grid_x.t().flatten()
        elif mode == 3:    # reverse col-major
            grid_y, grid_x = grid_y.t().flatten().flip(0), grid_x.t().flatten().flip(0)
        else:              # row-major
            grid_y, grid_x = grid_y.flatten(), grid_x.flatten()

        x_y, x_x = x_seq[..., : self.dim // 2], x_seq[..., self.dim // 2 :]
        return torch.cat([self._apply_1d(x_y, grid_y), self._apply_1d(x_x, grid_x)], dim=-1)


class SS2DBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=3, expand=2):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.in_proj_m = nn.Linear(dim, dim)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=d_conv, padding=d_conv // 2, groups=dim)
        self.in_proj_s = nn.Linear(dim, dim)
        self.rope = RoPE2D(dim)

        if HAS_MAMBA:
            self.scans = nn.ModuleList([
                Mamba(d_model=dim, d_state=d_state, d_conv=4, expand=expand)
                for _ in range(4)
            ])
        else:
            self.scans = nn.ModuleList([
                nn.GRU(dim, dim, batch_first=True) for _ in range(4)
            ])

        self.out_norm = nn.LayerNorm(dim)
        self.out_proj = nn.Linear(dim, dim)

    def _scan_4_directions(self, x_2d):
        B, C, H, W = x_2d.shape
        s1 = x_2d.flatten(2).transpose(1, 2)
        s2 = torch.flip(s1, dims=[1])
        s3 = x_2d.transpose(2, 3).flatten(2).transpose(1, 2)
        s4 = torch.flip(s3, dims=[1])

        seqs = [self.rope(s, H, W, mode=i) for i, s in enumerate((s1, s2, s3, s4))]
        outs = []
        for idx, seq in enumerate(seqs):
            if HAS_MAMBA:
                y = self.scans[idx](seq)
            else:
                y, _ = self.scans[idx](seq)
            outs.append(y)

        y1 = outs[0]
        y2 = torch.flip(outs[1], dims=[1])
        y3 = outs[2].transpose(1, 2).view(B, C, W, H).transpose(2, 3).flatten(2).transpose(1, 2)
        y4 = torch.flip(outs[3], dims=[1]).transpose(1, 2).view(B, C, W, H).transpose(2, 3).flatten(2).transpose(1, 2)
        return (y1 + y2 + y3 + y4) / 4.0

    def forward(self, x):
        B, C, H, W = x.shape
        shortcut = x
        x_seq = self.norm1(x.flatten(2).transpose(1, 2))
        v_m = F.silu(self.dw_conv(self.in_proj_m(x_seq).transpose(1, 2).view(B, C, H, W)))
        v_s = F.silu(self.in_proj_s(x_seq))
        v_ss2d = self._scan_4_directions(v_m)
        v_out = self.out_proj(v_s * self.out_norm(v_ss2d))
        return shortcut + v_out.transpose(1, 2).view(B, C, H, W)


class PatchMerging2D(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Conv2d(dim, dim * 2, kernel_size=2, stride=2)
        self.norm = nn.BatchNorm2d(dim * 2)

    def forward(self, x):
        return self.norm(self.conv(x))


class GDLM(nn.Module):
    def __init__(self, img_size=224, patch_size=4, in_chans=3, num_classes=1024,
                 embed_dim=96, depths=(3, 6, 21, 6), num_heads=(2, 4, 8, 16),
                 depth_divisor=3, **kwargs):
        super().__init__()
        self.patch_embed = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size),
            nn.BatchNorm2d(embed_dim),
        )
        self.dpb = DynamicPositionBias(embed_dim)
        self.local_conv = nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)

        stage_blocks = [max(1, d // depth_divisor) for d in depths]
        stages = []
        dim = embed_dim
        for i, num_blk in enumerate(stage_blocks):
            stages.append(nn.Sequential(*[SS2DBlock(dim=dim) for _ in range(num_blk)]))
            if i < len(stage_blocks) - 1:
                stages.append(PatchMerging2D(dim))
                dim *= 2

        self.stages = nn.Sequential(*stages)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(dim, num_classes)

    def forward(self, x):
        x = self.patch_embed(x)
        x = self.dpb(x)
        x = x + self.local_conv(x)
        x = self.stages(x)
        x = self.pool(x).flatten(1)
        return self.head(x)