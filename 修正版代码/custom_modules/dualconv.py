"""DualConv，双路轻量卷积（对齐论文结构）"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class DualConv(nn.Module):
    def __init__(self, in_channels, out_channels, k: int = 3, s: int = 1, g: int = 4):
        super().__init__()
        # 分组数必须同时整除 in / out
        g = max(1, math.gcd(int(g), math.gcd(int(in_channels), int(out_channels))))
        self.groups = g
        p = k // 2

        # 支路 1：3x3 分组卷积（局部感受野，参数少）
        self.conv_g = nn.Conv2d(in_channels, out_channels, k, s, p, groups=g, bias=False)
        # 支路 2：1x1 点卷积（跨通道信息）
        self.conv_p = nn.Conv2d(in_channels, out_channels, 1, s, 0, bias=False)

        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.conv_g(x) + self.conv_p(x)     # 并联相加
        y = F.channel_shuffle(y, self.groups)   # 组间信息交换
        return self.act(self.bn(y))
