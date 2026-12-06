"""
HM-DEIM 编码器 V2 —— 严格按论文 §3 的数据流实现（本次修改版）。

与 V1（hmdeim_encoder.py）的三处关键差异
---------------------------------------------------------------------------------
1. **没有 PAN**（论文 §3 L188: "HGE takes over the role of upsampling path in
   CNN-based Cross-scale Feature Fusion (CCFF)"）。V1 补回了 PAN 并把 MWHL 接在
   PAN 下采样位，与论文不符。V2 只保留 FPN top-down，直接输出三尺度特征。
2. **FuseModule 输出最小尺度 20×20**（V1 沿用 GHybridEncoder 的中间尺度 40×40）。
   论文 §3 L199-201: "MWHLs are used to resize F^{ms} into tensor F with the same
   shape R^{C×W_n×H_n}" —— 三层 backbone 特征经 MWHL 统一缩放到最小尺度。
   实现为 2 个 downsample（每个是一个 MWHL）、**无 upsample**：
       f3(80×80) --MWHL_1--> 40×40 --MWHL_2--> 20×20
       f4(40×40) ------------ MWHL_2 --> 20×20   （与 f3 第二级共享 MWHL_2）
       f5(20×20) ------------------------------> 20×20 （直通）
       concat(3C, 20×20) --1×1 conv--> C, 20×20
3. **hgfuse 不再下采样**：Y_hg 已是 20×20，直接与 P5 concat 融合，
   EnCover 仍在 20×20（640 固定输入下的 P5 分辨率，与作者既有实现一致）。

MWHL 采用 mwhl_paper_strict.py::MWHL_Paper_1x1（论文式(3) 的 ResB_{1x1}）；
mwhl_strict=False 可切回仓库现版 MWHL_Paper。

消融开关（论文 Table 5 / Table 6）：
    use_hyper_graph : False → 去掉整个 HGE（超图分支）
    use_encover     : False → EnCover 退回标准自注意力
    use_mwhl        : False → Fuse 的 MWHL 退回 AvgPool2d（最小尺度对照）
"""

import copy
from collections import OrderedDict
from typing import List, Optional

import torch
import torch.nn as nn

from ..core import register
from .hybrid_encoder2 import (
    ConvNormLayer_fuse,
    EnCover,
    HyperGraph,
    RepNCSPELAN4,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .MWHL import MWHL_Paper
from .mwhl_paper_strict import MWHL_Paper_1x1

__all__ = ['HMDEIMEncoderV2', 'MWHLFuseModule', 'HGEHyperGraph']


class MWHLFuseModule(nn.Module):
    """把三层多尺度特征融合到最小尺度（20×20），仅用 2 个 MWHL downsample。

    输入 f3/f4/f5 已由 input_proj 统一到 hidden_dim 通道。
    原 GHybridEncoder::FuseModule 用 AvgPool(f3) + Upsample(f5) 对齐到 f4 的 40×40；
    本模块按论文改为 f4 的尺度也不需要 —— 统一到 f5 的 20×20：

        f3(80) --MWHL_1--> 40 --MWHL_2--> 20
        f4(40) --------------MWHL_2--> 20
        f5(20) ------------------------> 20

    MWHL_2 被 f3 第二级与 f4 共用（都是 40→20 的同一次下采样操作），
    因此模块内恰好 2 个 downsample，符合用户描述。

    Args:
        c_in: 输入/输出通道数（hidden_dim）。
        use_mwhl: True 用 MWHL；False 退回 AvgPool2d（Table 5 消融对照）。
        mwhl_strict: True 用论文式(3) 的 ResB_{1x1} 严格版。
        act: conv_out 后的激活函数。
    """

    def __init__(self, c_in: int, use_mwhl: bool = True,
                 mwhl_strict: bool = True, act: str = 'silu'):
        super().__init__()
        self.c_in = c_in
        self.use_mwhl = use_mwhl
        self.mwhl_strict = mwhl_strict

        mwhl_cls = MWHL_Paper_1x1 if mwhl_strict else MWHL_Paper

        def _make_downsample():
            if use_mwhl:
                return mwhl_cls(channel=c_in, wave='haar')
            return nn.AvgPool2d(kernel_size=2, stride=2)

        # downsample_1: f3 80×80 → 40×40
        self.downsample_1 = _make_downsample()
        # downsample_2: 40×40 → 20×20（f3 第二级 + f4 共用）
        self.downsample_2 = _make_downsample()
        # 3C → C 的 1×1 融合（原 FuseModule 的 conv_out）
        self.conv_out = ConvNormLayer_fuse(c_in * 3, c_in, 1, 1, act=act)

    def forward(self, x: List[torch.Tensor]) -> torch.Tensor:
        """融合三层特征为单张 20×20 特征图。

        Args:
            x: [f3, f4, f5]，空间尺寸依次为 80×80 / 40×40 / 20×20（640 输入）。

        Returns:
            融合特征 [B, C, 20, 20]。
        """
        x3 = self.downsample_1(x[0])       # 80 → 40
        x3 = self.downsample_2(x3)         # 40 → 20
        x4 = self.downsample_2(x[1])       # 40 → 20
        x5 = x[2]                          # 20（直通，无上采样）
        return self.conv_out(torch.cat([x3, x4, x5], dim=1))


class HGEHyperGraph(HyperGraph):
    """HyperGraph 的 Fuse 替换为论文版 MWHLFuseModule（输出 20×20）。

    其余三分支（K=2 并行 C3AH 高阶 + DSC3k 低阶 + shortcut）完全复用
    hybrid_encoder2.py::HyperGraph，保证与作者原始 HGE 实现一致。
    """

    def __init__(self, c1: int, c2: int, use_mwhl: bool = True,
                 mwhl_strict: bool = True, act: str = 'silu', **kwargs):
        super().__init__(c1, c2, **kwargs)
        # 覆盖父类创建的 AvgPool+Upsample 版 FuseModule
        self.fuse = MWHLFuseModule(c1, use_mwhl=use_mwhl,
                                   mwhl_strict=mwhl_strict, act=act)


@register()
class HMDEIMEncoderV2(nn.Module):
    """HM-DEIM 编码器 V2：HGE（MWHL-Fuse + 超图分支 + EnCover）+ FPN，**无 PAN**。

    Attributes:
        use_hyper_graph: 是否启用 HGE（Table 5 消融开关）。
        use_encover: True 用 EnCover，False 用标准自注意力（Table 6 消融开关）。
        use_mwhl: Fuse 中是否用 MWHL（False → AvgPool2d，Table 5 消融开关）。
        mwhl_strict: True 用论文式(3) 的 ResB_{1x1} 严格版。
    """

    __share__ = ['eval_spatial_size', ]

    def __init__(self,
                 in_channels: List[int] = [512, 1024, 2048],
                 feat_strides: List[int] = [8, 16, 32],
                 hidden_dim: int = 256,
                 nhead: int = 8,
                 dim_feedforward: int = 1024,
                 dropout: float = 0.,
                 enc_act: str = 'gelu',
                 use_encoder_idx: List[int] = [2],
                 num_encoder_layers: int = 1,
                 pe_temperature: int = 10000,
                 expansion: float = 1.0,
                 depth_mult: float = 1.0,
                 act: str = 'silu',
                 eval_spatial_size: Optional[List[int]] = None,
                 version: str = 'dfine',
                 use_hyper_graph: bool = True,
                 use_encover: bool = True,
                 use_mwhl: bool = True,
                 mwhl_strict: bool = True,
                 ):
        super().__init__()
        self.in_channels = in_channels
        self.feat_strides = feat_strides
        self.hidden_dim = hidden_dim
        self.use_encoder_idx = use_encoder_idx
        self.num_encoder_layers = num_encoder_layers
        self.pe_temperature = pe_temperature
        self.eval_spatial_size = eval_spatial_size
        self.use_hyper_graph = use_hyper_graph
        self.use_encover = use_encover
        self.use_mwhl = use_mwhl
        self.mwhl_strict = mwhl_strict
        self.out_channels = [hidden_dim for _ in range(len(in_channels))]
        self.out_strides = feat_strides

        # ---- 通道投影：backbone 三层 → hidden_dim ----
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                ('norm', nn.BatchNorm2d(hidden_dim)),
            ]))
            self.input_proj.append(proj)

        # ---- HGE：MWHL-Fuse(20×20) + 三分支超图建模 → Y_hg(20×20) ----
        if use_hyper_graph:
            self.hyper_graph = HGEHyperGraph(
                hidden_dim, hidden_dim,
                use_mwhl=use_mwhl, mwhl_strict=mwhl_strict, act=act)
            # Y_hg 已是 20×20，直接与 P5 concat 融合（原 V1 此处还有一步下采样）
            self.fuse_conv = ConvNormLayer_fuse(
                hidden_dim * 2, hidden_dim, 1, stride=1, padding=0, act='silu')

        # ---- EnCover（或标准自注意力）----
        if use_encover:
            assert num_encoder_layers == 1, \
                'EnCover 仅支持 num_encoder_layers=1。'
            encoder_layer = EnCover(
                hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, activation=enc_act)
        else:
            encoder_layer = TransformerEncoderLayer(
                hidden_dim, nhead=nhead, dim_feedforward=dim_feedforward,
                dropout=dropout, activation=enc_act)
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))
        ])

        # ---- FPN 自顶向下（CCFF upsampling path）----
        # 论文 §3: HGE takes over the role of upsampling path —— 保留 FPN 结构，
        # 但由 HGE 提供语义增强特征；PAN 自底向上路径整段删除。
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2,
                             round(expansion * hidden_dim // 2),
                             round(3 * depth_mult), act=act)
            )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """预缓存 eval 分辨率下的 2D sin-cos 位置编码（标准自注意力路径用）。"""
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride,
                    self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """构造 2D sin-cos 位置编码 [1, h*w, embed_dim]。"""
        grid_w = torch.arange(int(w), dtype=torch.float32)
        grid_h = torch.arange(int(h), dtype=torch.float32)
        grid_w, grid_h = torch.meshgrid(grid_w, grid_h, indexing='ij')
        assert embed_dim % 4 == 0, \
            'Embed dimension must be divisible by 4 for 2D sin-cos position embedding'
        pos_dim = embed_dim // 4
        omega = torch.arange(pos_dim, dtype=torch.float32) / pos_dim
        omega = 1. / (temperature ** omega)
        out_w = grid_w.flatten()[..., None] @ omega[None]
        out_h = grid_h.flatten()[..., None] @ omega[None]
        return torch.concat([out_w.sin(), out_w.cos(), out_h.sin(), out_h.cos()], dim=1)[None, :, :]

    def hgfuse(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """Y_hg(20×20) 与 P5(20×20) 同尺度拼接融合（无需下采样）。"""
        return self.fuse_conv(torch.cat([x1, x2], dim=1))

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """编码 backbone 三层特征，输出 FPN 三尺度特征（无 PAN）。

        Args:
            feats: backbone 输出 [S3, S4, S5]，640 输入下为 80/40/20 分辨率。

        Returns:
            [P3(80×80), P4(40×40), P5(20×20)]。
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # ---- HGE：MWHL-Fuse 把三层缩放到 20×20 → 超图三分支 → Y_hg(20×20) ----
        if self.use_hyper_graph:
            hg = self.hyper_graph(proj_feats)          # [B, C, 20, 20]
            proj_feats[2] = self.hgfuse(hg, proj_feats[2])

        # ---- EnCover 空间注意力（替代原 Transformer encoder）----
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                if self.use_encover:
                    memory = self.encoder[i](proj_feats[enc_ind])
                else:
                    src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                    if self.training or self.eval_spatial_size is None:
                        pos_embed = self.build_2d_sincos_position_embedding(
                            w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                    else:
                        pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
                    memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(
                    -1, self.hidden_dim, h, w).contiguous()

        # ---- FPN 自顶向下；**无 PAN** ----
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = nn.functional.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        # [B, 256, 80, 80] / [B, 256, 40, 40] / [B, 256, 20, 20]
        return inner_outs
