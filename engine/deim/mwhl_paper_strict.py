"""
MWHL 的论文严格版实现（sn-article.tex §3.2 式(1)-(3)）。

本文件为**新增**文件，不修改 engine/deim/MWHL.py，以免影响正在运行的对比实验。

与 engine/deim/MWHL.py::MWHL_Paper 的唯一差异：残差块 ResB 的卷积核尺寸。

论文原文（sn-article.tex L241-L248）：
    "Finally, X_low and X_high are concatenated and passed through a residual
     block ResB to reduce the channel dimension back to C:
        Y = ResB_{1x1}([X_low; X_high])"
式(3) 的下标 1×1 明确指示 ResB 内部使用 1×1 卷积。而仓库现版 MWHL_Paper 沿用了
MWHL.py::ResidualLeakBlock（3×3 投影 + 5×5 主干 + 3×3），单个 MWHL 即占 2.82M 参数，
两个 MWHL 带来 +6.0M 增量，与论文 Table 5 的 "+MWHL 仅 +0.7M" 严重不符。

本实现的 ResB 采用 1×1 卷积：
    ResB(x) = act( BN(conv1x1(x)) + BN(conv1x1(act(BN(conv1x1(x))))) )
输入输出均为 C 通道、空间尺寸不变，保留残差连接的稳定性。

参数量核对（hidden_dim=256）：
    MWHL 严格版  conv_D(1×1, 4C→C) 0.262M + ResB(1×1) 0.131M = 0.393M
    仓库现版    conv_D 0.262M + ResidualLeakBlock(5×5) 2.820M = 3.083M
    两级 MWHL 相对 SCDown 的净增量：严格版 +0.65M，仓库现版 +6.03M
    → 论文 Table 5「+MWHL」一行标注 +0.7M，与严格版吻合。

公式对应
---------------------------------------------------------------------------------
    式(1) mix pooling   X_mp = α·MaxPool2d(f) + β·AvgPool2d(f)，默认 α=β=0.33
    式(2) Haar 分解     X_LL / X_LH / X_HL / X_HH，各 C×H/2×W/2
          低频相加      X_low = X_mp + X_LL        （C×H/2×W/2）
          高频拼接      X_high = [X_LH; X_HL; X_HH]（3C×H/2×W/2）
    式(3) 融合输出      Y = ResB_{1×1}([X_low; X_high]) → C×H/2×W/2
"""

from typing import Optional

import torch
import torch.nn as nn

from .MWHL import DWT_2D

__all__ = ['MWHL_Paper_1x1', 'ResBlock1x1']


class ResBlock1x1(nn.Module):
    """论文式(3) 的 ResB_{1×1}：1×1 卷积残差块。

    与 engine/deim/MWHL.py::ResidualLeakBlock 的外部接口一致（forward 接受
    [B, C, H, W] 并返回同形状张量），因此可直接替换 MWHL_Paper.ResBlock。

    Attributes:
        in_channels: 输入通道数。
        out_channels: 输出通道数。
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
        )
        self.body = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )
        self.relu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入张量 [B, C, H, W]。

        Returns:
            与输入同形状的张量 [B, C, H, W]。
        """
        x = self.proj(x)
        residual = x
        x = self.body(x)
        return self.relu(x + residual)


class MWHL_Paper_1x1(nn.Module):
    """论文版 MWHL（mix pooling + Haar 分解 + 1×1 残差融合），对应 §3.2 式(1)-(3)。

    与 engine/deim/MWHL.py::MWHL_Paper 的计算流程完全一致，仅残差块换成 1×1 版本。

    Args:
        channel: 输入/输出通道数 C。
        wave: 小波基，默认 'haar'（论文 L230 明确为 Haar）。
        alpha: mix pooling 中 max pooling 的权重，默认 0.33（论文 L228）。
        beta: mix pooling 中 avg pooling 的权重，默认 0.33（论文 L228）。

    Attributes:
        channel: 通道数 C。
        alpha: max pooling 权重。
        beta: avg pooling 权重。
    """

    def __init__(self, channel: int = 32, wave: str = 'haar',
                 alpha: float = 0.33, beta: float = 0.33):
        super().__init__()
        self.channel = channel
        self.alpha = alpha
        self.beta = beta

        # 分支A：mix pooling（式(1)）
        self.maxpool = nn.MaxPool2d(2, 2)
        self.avgpool = nn.AvgPool2d(2, 2)

        # 分支B：Haar DWT 四子带（式(2)）
        self.dwt = DWT_2D(wave)

        # 融合（式(3)）：4C -> C 的 1×1 降维 + 1×1 残差块
        self.conv_D = nn.Conv2d(channel * 4, channel, kernel_size=1, stride=1, padding=0)
        self.ResBlock = ResBlock1x1(channel, channel)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播。

        Args:
            x: 输入特征 [B, C, H, W]，H/W 需为偶数（DWT 按 2 倍下采样）。

        Returns:
            下采样后的特征 [B, C, H/2, W/2]。
        """
        # 式(1) 分支A：max/avg 加权求和的 mix pooling
        x_mp = self.alpha * self.maxpool(x) + self.beta * self.avgpool(x)

        # 式(2) 分支B：DWT 分解为 LL/LH/HL/HH 四个子带
        x_ll, x_lh, x_hl, x_hh = self.dwt(x).split(self.channel, dim=1)

        # 式(2) 低频相加 + 三个高频沿通道拼接，再与低频拼接成 4C
        x_low = x_mp + x_ll
        x_high = torch.cat([x_lh, x_hl, x_hh], dim=1)
        x_fuse = torch.cat([x_low, x_high], dim=1)

        # 式(3) 1×1 降维 + 残差融合
        y = self.conv_D(x_fuse)
        return self.ResBlock(y)
