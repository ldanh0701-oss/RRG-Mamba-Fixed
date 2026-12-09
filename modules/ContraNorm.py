import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ContraNorm(nn.Module):
    def __init__(self, dim, scale=0.1, dual_norm=False, pre_norm=False, temp=1.0,
                 learnable=False, positive=False, identity=False):
        super().__init__()
        if learnable and scale > 0:
            self.scale = nn.Parameter(torch.ones(1) * math.log(scale))
        else:
            self.scale = scale
        self.dual_norm = dual_norm
        self.pre_norm = pre_norm
        self.temp = temp
        self.learnable = learnable
        self.positive = positive
        self.identity = identity
        self.layernorm = nn.LayerNorm(dim, eps=1e-6)

    def forward(self, x):
        if self.scale > 0.0:
            xn = F.normalize(x, dim=2)
            if self.pre_norm:
                x = self.layernorm(x)
            sim = torch.bmm(xn, xn.transpose(1, 2)) / self.temp
            if self.dual_norm:
                sim = F.softmax(sim, dim=2) + F.softmax(sim, dim=1)
            else:
                sim = F.softmax(sim, dim=2)
            x_neg = torch.bmm(sim, xn)
            if not self.positive:
                if self.learnable:
                    x = (1 + torch.exp(self.scale)) * x - torch.exp(self.scale) * x_neg
                elif self.identity:
                    x = (1 + self.scale) * x - self.scale * x_neg
                else:
                    x = x - self.scale * x_neg
            else:
                if self.learnable:
                    x = (1 - torch.exp(self.scale)) * x + torch.exp(self.scale) * x_neg
                elif self.identity:
                    x = (1 - self.scale) * x + self.scale * x_neg
                else:
                    x = x + self.scale * x_neg
        return self.layernorm(x)