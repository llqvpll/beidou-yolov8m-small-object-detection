"""EMA 注意力模块（轻量化实现）"""
import torch
import torch.nn as nn


class EMAAttention(nn.Module):
    def __init__(self, in_channels, out_channels, groups: int = 32):
        super().__init__()
        assert in_channels == out_channels, (
            f"EMAAttention 不改变通道数，但收到 in={in_channels}, out={out_channels}；"
            f"请检查 yaml 中 nominal 通道值是否与该层输入一致。"
        )
        # groups 必须整除通道数，这里做一次“向下取整”的容错
        g = min(groups, in_channels)
        while in_channels % g != 0 and g > 1:
            g //= 2
        self.groups = g

        # 方向池化后的通道融合（BN + SiLU 补上原实现缺失的归一化与非线性）
        self.pool_conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
        )
        # 3x3 分组卷积 + 通道映射
        self.conv3 = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=g, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(inplace=True),
            nn.Conv2d(in_channels, out_channels, 1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        avg_w = x.mean(dim=2, keepdim=True)   # (B, C, 1, W)
        avg_h = x.mean(dim=3, keepdim=True)   # (B, C, H, 1)
        y = self.pool_conv(avg_h) + self.pool_conv(avg_w)  # 广播相加 -> (B, C, H, W)
        y = self.conv3(y)
        return x * y.sigmoid()                # 门控（sigmoid ∈ (0,1)，此处是可选的抑制项）
