"""
HM-DEIM 完整模型编码器（论文 sn-article.tex §3.2 + §3.3 的组合实现）。

本文件为**新增**文件，不修改 engine/deim/hybrid_encoder.py 与 engine/deim/hybrid_encoder2.py，
以免影响正在运行的对比实验。

模型组成与论文的对应关系
---------------------------------------------------------------------------------
论文 §3.3「Hyper-graph Enhanced Encoder (HGE)」：
    多尺度特征 f3/f4/f5 → reshape 对齐到同一尺寸 → 通道拼接 → 1×1 卷积融合 → 沿通道拆分为
    高阶（K=2 并行 C3AH）/ 低阶（DSC3k）/ shortcut 三分支 → 拼接 → 1×1 卷积 → Y_hg；
    随后由 EnCover 作为**空间注意力精修**，其输入 I 定义在 W_hge/2 分辨率上。
    本实现沿用 hybrid_encoder2.py::GHybridEncoder 的 HGE 接线（作者原始方案）：
        HyperGraph(256, 256) 输出单张融合图 Y_hg（40×40）
          → hgfuse：Y_hg 下采样后与 P5 拼接融合（20×20）
          → EnCover 作用于 20×20（即 W_hge/2，符合论文 §3.3 的输入约定）

论文 §3.2「Mix pooling-Wavelet Hybrid Layer (MWHL)」：
    MWHL 替换 CCFF（EHE）**自底向上路径（PAN）的下采样算子**（原 SCDown），
    接线位置与 hybrid_encoder.py::HybridEncoder 的 use_mwhl 完全一致。
    原 GHybridEncoder 把 PAN 整段注释掉了（无下采样位），故此处补回 PAN 并以 MWHL 下采样。
    式(3) 写作 ResB_{1×1}，故默认采用 mwhl_paper_strict.py::MWHL_Paper_1x1；
    mwhl_strict=False 时改用仓库现版 MWHL_Paper（含 5×5 卷积残差块）。

论文 Table 5 / Table 6 的消融通过三个开关在配置层表达，无需改代码：
    use_hyper_graph : False → 去掉超图分支（Table 5）
    use_mwhl        : False → MWHL 退回 SCDown（Table 5）
    use_encover     : False → EnCover 退回标准 Transformer 自注意力（Table 6「-Encover」）

固定输入尺寸约定
---------------------------------------------------------------------------------
EnCover 位于 P5，其空间注意力在固定 640×640 输入下对应 20×20 网格（论文式(5) 之前的 I）。
因此训练/验证统一固定 640×640：
    - 训练：train_dataloader.collate_fn.base_size_repeat 置空 → 关闭多尺度缩放；
    - 验证：val_dataloader 的 Resize [640, 640]；
    - 解码器：eval_spatial_size [640, 640] 的 anchors/valid_mask 缓存与之一致。
"""

import copy
from collections import OrderedDict
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..core import register
from .hybrid_encoder2 import (
    ConvNormLayer_fuse,
    EnCover,
    HyperGraph,
    RepNCSPELAN4,
    SCDown,
    TransformerEncoder,
    TransformerEncoderLayer,
)
from .MWHL import MWHL_Paper
from .mwhl_paper_strict import MWHL_Paper_1x1

__all__ = ['HMDEIMEncoder']


@register()
class HMDEIMEncoder(nn.Module):
    """HM-DEIM 编码器 = HGE（超图分支 + EnCover 空间注意力）+ MWHL 下采样。

    与 hybrid_encoder2.py::GHybridEncoder 的差异：
        1. 补回 CCFF 自底向上（PAN）路径，下采样算子可选 MWHL_Paper（论文 §3.2）；
        2. 增加 use_hyper_graph / use_encover / use_mwhl 三个消融开关。

    Attributes:
        use_hyper_graph: 是否启用超图分支（论文 §3.3；Table 5 消融开关）。
        use_encover: True 用 EnCover 空间注意力，False 用标准 Transformer 自注意力
            （论文 Table 6「-Encover」）。
        use_mwhl: True 用 MWHL 下采样，False 退回 SCDown（论文 Table 5 消融开关）。
        mwhl_strict: True 用论文式(3) 的 ResB_{1×1}（严格版，参数增量与 Table 5 吻合）；
            False 用仓库现版 MWHL_Paper（含 5×5 卷积残差块，参数增量约 +6.0M）。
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

        # ---- 通道投影：各尺度统一到 hidden_dim ----
        self.input_proj = nn.ModuleList()
        for in_channel in in_channels:
            proj = nn.Sequential(OrderedDict([
                ('conv', nn.Conv2d(in_channel, hidden_dim, kernel_size=1, bias=False)),
                ('norm', nn.BatchNorm2d(hidden_dim))
            ]))
            self.input_proj.append(proj)

        # ---- HGE：超图分支（论文 §3.3）----
        if use_hyper_graph:
            # 单图输出（hidden_dim 通道），对应论文「produces a single feature map Y_hg」
            self.hyper_graph = HyperGraph(hidden_dim, hidden_dim)
            # hgfuse：把 Y_hg 下采样后与 P5 拼接融合，供 EnCover 在 W_hge/2 上做空间注意力
            self.downsample = nn.Conv2d(hidden_dim, hidden_dim, 3, stride=2, padding=1)
            self.fuse_conv = ConvNormLayer_fuse(hidden_dim * 2, hidden_dim, 1, stride=1, padding=0, act='silu')

        # ---- Encoder：EnCover 空间注意力 或 标准自注意力 ----
        if use_encover:
            # EnCover 的 forward 期望 [B, C, H, W] 输入并返回 [B, H*W, C]；
            # 多层堆叠时第二层将拿到 [B, H*W, C]，与其残差展平逻辑不兼容。
            assert num_encoder_layers == 1, \
                'EnCover 仅支持 num_encoder_layers=1（论文实现中 EnCover 即单层空间注意力）。'
            encoder_layer = EnCover(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act,
            )
        else:
            # Table 6「-Encover」变体：退回 DEIM 原生 Transformer 自注意力编码层。
            encoder_layer = TransformerEncoderLayer(
                hidden_dim,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                activation=enc_act,
            )
        self.encoder = nn.ModuleList([
            TransformerEncoder(copy.deepcopy(encoder_layer), num_encoder_layers)
            for _ in range(len(use_encoder_idx))
        ])

        # ---- CCFF 自顶向下（FPN）----
        self.lateral_convs = nn.ModuleList()
        self.fpn_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1, 0, -1):
            if version == 'dfine':
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1))
            else:
                self.lateral_convs.append(ConvNormLayer_fuse(hidden_dim, hidden_dim, 1, 1, act=act))
            self.fpn_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2,
                             round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act)
                if version == 'dfine' else
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2,
                             round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act)
            )

        # ---- CCFF 自底向上（PAN）：下采样算子为 MWHL_Paper（论文 §3.2）----
        self.downsample_convs = nn.ModuleList()
        self.mwhl_downsample = nn.ModuleList()
        self.pan_blocks = nn.ModuleList()
        for _ in range(len(in_channels) - 1):
            if use_mwhl:
                # 输入/输出均为 hidden_dim 通道、空间减半，与 SCDown 对齐。
                # mwhl_strict=True 用论文式(3) 的 ResB_{1×1}（参数量与 Table 5 的 +0.7M 吻合）；
                # mwhl_strict=False 用仓库现版 MWHL_Paper（含 5×5 卷积的残差块）。
                mwhl_cls = MWHL_Paper_1x1 if mwhl_strict else MWHL_Paper
                self.mwhl_downsample.append(mwhl_cls(channel=hidden_dim, wave='haar'))
            else:
                self.downsample_convs.append(
                    nn.Sequential(SCDown(hidden_dim, hidden_dim, 3, 2, act=act))
                    if version == 'dfine' else ConvNormLayer_fuse(hidden_dim, hidden_dim, 3, 2, act=act)
                )
            self.pan_blocks.append(
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2,
                             round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act)
                if version == 'dfine' else
                RepNCSPELAN4(hidden_dim * 2, hidden_dim, hidden_dim * 2,
                             round(expansion * hidden_dim // 2), round(3 * depth_mult), act=act)
            )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        """预缓存 eval 分辨率下的 2D sin-cos 位置编码（标准自注意力路径使用）。"""
        if self.eval_spatial_size:
            for idx in self.use_encoder_idx:
                stride = self.feat_strides[idx]
                pos_embed = self.build_2d_sincos_position_embedding(
                    self.eval_spatial_size[1] // stride, self.eval_spatial_size[0] // stride,
                    self.hidden_dim, self.pe_temperature)
                setattr(self, f'pos_embed{idx}', pos_embed)

    @staticmethod
    def build_2d_sincos_position_embedding(w, h, embed_dim=256, temperature=10000.):
        """构造 2D sin-cos 位置编码。

        Args:
            w: 特征图宽度（格子数）。
            h: 特征图高度（格子数）。
            embed_dim: 嵌入维度，需能被 4 整除。
            temperature: sin-cos 频率基数。

        Returns:
            形状 [1, h*w, embed_dim] 的位置编码张量。
        """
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
        """把超图输出 Y_hg 下采样后与 P5 特征融合。

        Args:
            x1: 超图融合图 Y_hg（P4 分辨率）。
            x2: P5 特征（同一 hidden_dim 通道）。

        Returns:
            融合后的 P5 特征（hidden_dim 通道，P5 分辨率）。
        """
        y1 = self.downsample(x1)
        y1 = self.fuse_conv(torch.cat([y1, x2], dim=1))
        return y1

    def forward(self, feats: List[torch.Tensor]) -> List[torch.Tensor]:
        """编码多尺度特征。

        Args:
            feats: backbone 输出的多尺度特征列表，通道数与 in_channels 对应。

        Returns:
            特征列表 [P3(80×80), P4(40×40), P5(20×20)]（640 输入下），供解码器使用。
        """
        assert len(feats) == len(self.in_channels)
        proj_feats = [self.input_proj[i](feat) for i, feat in enumerate(feats)]

        # ---- HGE：多尺度超图分支（论文 §3.3，式(1)-(5)）----
        # HyperGraph 输出单张融合图 Y_hg（40×40），经 hgfuse 下采样后与 P5 融合，
        # EnCover 随后在半分辨率（20×20）上做空间注意力。
        if self.use_hyper_graph:
            hg = self.hyper_graph(proj_feats)
            proj_feats[2] = self.hgfuse(hg, proj_feats[2])

        # ---- Encoder：EnCover 空间注意力 或 标准自注意力 ----
        if self.num_encoder_layers > 0:
            for i, enc_ind in enumerate(self.use_encoder_idx):
                h, w = proj_feats[enc_ind].shape[2:]
                if self.use_encover:
                    # EnCover 直接在 [B, C, H, W] 上做卷积投影 + 注意力，返回 [B, H*W, C]
                    memory = self.encoder[i](proj_feats[enc_ind])
                else:
                    src_flatten = proj_feats[enc_ind].flatten(2).permute(0, 2, 1)
                    if self.training or self.eval_spatial_size is None:
                        pos_embed = self.build_2d_sincos_position_embedding(
                            w, h, self.hidden_dim, self.pe_temperature).to(src_flatten.device)
                    else:
                        pos_embed = getattr(self, f'pos_embed{enc_ind}', None).to(src_flatten.device)
                    memory = self.encoder[i](src_flatten, pos_embed=pos_embed)
                proj_feats[enc_ind] = memory.permute(0, 2, 1).reshape(-1, self.hidden_dim, h, w).contiguous()

        # ---- CCFF 自顶向下（FPN）----
        inner_outs = [proj_feats[-1]]
        for idx in range(len(self.in_channels) - 1, 0, -1):
            feat_heigh = inner_outs[0]
            feat_low = proj_feats[idx - 1]
            feat_heigh = self.lateral_convs[len(self.in_channels) - 1 - idx](feat_heigh)
            inner_outs[0] = feat_heigh
            upsample_feat = F.interpolate(feat_heigh, scale_factor=2., mode='nearest')
            inner_out = self.fpn_blocks[len(self.in_channels) - 1 - idx](
                torch.concat([upsample_feat, feat_low], dim=1))
            inner_outs.insert(0, inner_out)

        # ---- CCFF 自底向上（PAN），下采样算子为 MWHL_Paper（论文 §3.2）----
        outs = [inner_outs[0]]
        for idx in range(len(self.in_channels) - 1):
            feat_low = outs[-1]
            feat_height = inner_outs[idx + 1]
            downsample_feat = self.mwhl_downsample[idx](feat_low) if self.use_mwhl \
                else self.downsample_convs[idx](feat_low)
            out = self.pan_blocks[idx](torch.concat([downsample_feat, feat_height], dim=1))
            outs.append(out)

        # 1 256 80 80 / 1 256 40 40 / 1 256 20 20
        return outs
