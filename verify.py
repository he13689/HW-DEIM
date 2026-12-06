# -*- coding: utf-8 -*-
"""
HM-DEIM V2 验证脚本（CPU，不占 GPU、不写输出目录）。

验证 V2 相对 V1 / 论文的关键结构：
  A) V2 编码器类型、开关状态；
  B) **无 PAN**（无 pan_blocks / mwhl_downsample / downsample_convs）；
  C) **Fuse 内 2 个 MWHL downsample、无 upsample**，Fuse 输出 20×20；
  D) 三层 backbone 特征经 MWHL 统一到 20×20 后送 HGE；Y_hg 20×20；
  E) FPN top-down 三尺度输出 [80,40,20]；
  F) 固定 640、真实 batch 前向/损失/反向、AMP(bfloat16) 前向；
  G) 参数量记录。
"""
import os
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
if REPO not in sys.path:
    sys.path.insert(0, REPO)
import torch

from engine.deim.hmdeim_encoder_v2 import HMDEIMEncoderV2  # noqa: F401
from engine.core.yaml_config import YAMLConfig

DEV = 'cpu'
CFG = 'configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml'
RESULTS = []


def check(name, ok, detail=''):
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f' | {detail}' if detail else ''), flush=True)
    RESULTS.append((name, bool(ok), str(detail)))


def build(cfg_path, batch_size=2):
    cfg = YAMLConfig(cfg_path)
    cfg.yaml_cfg['HGNetv2']['pretrained'] = False
    cfg.yaml_cfg['train_dataloader']['num_workers'] = 0
    cfg.yaml_cfg['train_dataloader']['total_batch_size'] = batch_size
    return cfg


def synth(batch=1, size=640):
    imgs = torch.rand(batch, 3, size, size, device=DEV)
    targets = [{'boxes': torch.tensor([[0.5, 0.5, 0.3, 0.4]], device=DEV),
                'labels': torch.tensor([1], device=DEV)} for _ in range(batch)]
    return imgs, targets


def one_step(model, crit, imgs, targets):
    model.train()
    out = model(imgs, targets)
    assert 'pred_logits' in out and 'pred_boxes' in out
    ld = crit(out, targets)
    loss = sum(ld.values())
    loss.backward()
    model.eval()
    with torch.no_grad():
        oe = model(imgs)
    assert 'pred_logits' in oe and 'pred_boxes' in oe
    return loss


print('===== A/B/C) V2 结构与论文一致性（CPU）=====', flush=True)
cfg = model = enc = None
try:
    cfg = build(CFG)
    model = cfg.model.to(DEV)
    enc = model.encoder

    check('编码器类型为 HMDEIMEncoderV2', enc.__class__.__name__ == 'HMDEIMEncoderV2',
          enc.__class__.__name__)
    check('use_hyper_graph / use_encover / use_mwhl 全开',
          enc.use_hyper_graph and enc.use_encover and enc.use_mwhl)
    check('mwhl_strict=True（论文式(3) ResB_{1x1}）', enc.mwhl_strict is True)

    # ---- B) 无 PAN ----
    check('无 PAN：不存在 pan_blocks', not hasattr(enc, 'pan_blocks'))
    check('无 PAN：不存在 mwhl_downsample（旧 PAN 下采样位）',
          not hasattr(enc, 'mwhl_downsample'))
    check('无 PAN：不存在 downsample_convs（旧 PAN 下采样位）',
          not hasattr(enc, 'downsample_convs'))

    # ---- C) Fuse 内 2 个 MWHL、无 upsample ----
    fuse = enc.hyper_graph.fuse
    check('Fuse 类型为 MWHLFuseModule（论文版）',
          fuse.__class__.__name__ == 'MWHLFuseModule', fuse.__class__.__name__)
    check('Fuse 内 downsample 数量 = 2',
          hasattr(fuse, 'downsample_1') and hasattr(fuse, 'downsample_2'),
          f'downsample_1={type(fuse.downsample_1).__name__}, '
          f'downsample_2={type(fuse.downsample_2).__name__}')
    check('Fuse 内 2 个 downsample 均为 MWHL_Paper_1x1',
          all(type(getattr(fuse, n)).__name__ == 'MWHL_Paper_1x1'
              for n in ('downsample_1', 'downsample_2')))
    check('Fuse 内无 upsample（无 nn.Upsample / ConvTranspose2d）',
          not any(isinstance(m, (torch.nn.Upsample, torch.nn.ConvTranspose2d))
                  for m in fuse.modules()))
    check('MWHL 内部结构 = mixpool(max+avg) + DWT + ResB_1x1',
          all(hasattr(fuse.downsample_1, a)
              for a in ('maxpool', 'avgpool', 'dwt', 'conv_D', 'ResBlock')))

    # ---- D) 尺寸流：三层 → Fuse 20×20 → Y_hg 20×20 ----
    feats = [torch.rand(1, c, 640 // s, 640 // s, device=DEV)
             for c, s in zip(enc.in_channels, enc.feat_strides)]
    with torch.no_grad():
        proj = [enc.input_proj[i](f) for i, f in enumerate(feats)]
        check('输入三层尺寸 80/40/20',
              [tuple(p.shape[-2:]) for p in proj] == [(80, 80), (40, 40), (20, 20)])
        fused = fuse(proj)
        check('Fuse 输出 20×20（最小尺度，非中间尺度 40×40）',
              tuple(fused.shape[-2:]) == (20, 20), str(tuple(fused.shape)))
        hg = enc.hyper_graph(proj)
        check('Y_hg 输出 20×20 单图',
              tuple(hg.shape) == (1, enc.hidden_dim, 20, 20), str(tuple(hg.shape)))
        p5 = enc.hgfuse(hg, proj[2])
        check('hgfuse 同尺度融合（无下采样）输出 20×20',
              tuple(p5.shape[-2:]) == (20, 20), str(tuple(p5.shape)))
        memory = enc.encoder[0](p5)
        check('EnCover 输入 20×20、输出 [B,400,C] 序列',
              memory.dim() == 3 and memory.shape[1] == 400, str(tuple(memory.shape)))

    # ---- E) 三尺度输出 ----
    with torch.no_grad():
        outs = enc(feats)
    check('FPN 输出 3 尺度 [80×80, 40×40, 20×20]（无 PAN 直接返回 FPN）',
          [tuple(o.shape[-2:]) for o in outs] == [(80, 80), (40, 40), (20, 20)],
          str([tuple(o.shape) for o in outs]))

    # ---- F) 全链路 + 梯度 + AMP ----
    crit = cfg.criterion.to(DEV)
    imgs, targets = synth(batch=2)
    loss = one_step(model, crit, imgs, targets)
    check('前向/损失/反向/eval 全链路通过', True, f'loss={float(loss):.3f}')
    g_fuse = sum(1 for p in fuse.parameters() if p.grad is not None)
    g_hg = sum(1 for p in enc.hyper_graph.parameters() if p.grad is not None)
    g_en = sum(1 for p in enc.encoder.parameters() if p.grad is not None)
    check('Fuse/MWHL 参数有梯度', g_fuse > 0, f'{g_fuse} 个张量')
    check('超图分支参数有梯度', g_hg > 0, f'{g_hg} 个张量')
    check('EnCover 参数有梯度', g_en > 0, f'{g_en} 个张量')

    with torch.no_grad():
        with torch.autocast(device_type='cpu', dtype=torch.bfloat16):
            outs_amp = enc(feats)
    check('AMP(bfloat16) 前向通过（MWHL 的 DWT 半精度可用）', True,
          f'输出 dtype={outs_amp[0].dtype}')

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'  >> 可训练参数量: {n_params / 1e6:.2f}M', flush=True)
    n_enc = sum(p.numel() for p in enc.parameters() if p.requires_grad)
    print(f'  >> 编码器参数量: {n_enc / 1e6:.2f}M（V1 约 41M，去掉 PAN 后应显著下降）', flush=True)
    check('参数量低于 V1（PAN 删除生效）', n_enc / 1e6 < 37.0, f'{n_enc/1e6:.2f}M')
except Exception as e:
    check('A/B/C) V2 主线模型验证', False, repr(e))
    import traceback
    traceback.print_exc()

# ---- 固定 640 校验 ----
print('\n===== D) 固定 640 校验 =====', flush=True)
try:
    c2 = YAMLConfig(CFG)
    collate = c2.yaml_cfg['train_dataloader']['collate_fn']
    check('base_size_repeat 已置空（关闭多尺度）', collate.get('base_size_repeat') is None)
    check('base_size = 640', collate.get('base_size') == 640, str(collate.get('base_size')))
    check('eval_spatial_size = [640, 640]', c2.yaml_cfg.get('eval_spatial_size') == [640, 640])
    check('epoches = 100', c2.yaml_cfg.get('epoches') == 100)
    check('optimizer lr = 5e-5', c2.yaml_cfg['optimizer']['lr'] == 0.00005)
    check('backbone lr = 2e-5', c2.yaml_cfg['optimizer']['params'][0]['lr'] == 0.00002)
    check('weight_decay = 1e-4', c2.yaml_cfg['optimizer']['weight_decay'] == 0.0001)
    check('total_batch_size = 8', c2.yaml_cfg['train_dataloader']['total_batch_size'] == 8)
except Exception as e:
    check('D) 固定 640 校验', False, repr(e))

# ---- 真实数据前向（可选：需先把 SeaDronesSee 图片放入 datasets/seadronessee/train|valid）----
print('\n===== E) SeaDronesSee 真实 batch（CPU，可选）=====', flush=True)
_has_imgs = False
try:
    import glob
    _has_imgs = len(glob.glob('datasets/seadronessee/train/*')) > 0
except Exception:
    _has_imgs = False
if not _has_imgs:
    print('  [SKIP] 未找到训练图片（datasets/seadronessee/train/ 为空）。'
          '放入图片后将自动执行本段；不影响 A~D 结构验证。', flush=True)
else:
    try:
        cfg2 = build(CFG, batch_size=2)
        model2 = cfg2.model.to(DEV)
        crit2 = cfg2.criterion.to(DEV)
        imgs, targets = next(iter(cfg2.train_dataloader))
        check('真实 batch 为 640×640', tuple(imgs.shape[-2:]) == (640, 640), str(tuple(imgs.shape)))
        loss2 = one_step(model2, crit2, imgs.to(DEV),
                         [{k: (v.to(DEV) if torch.is_tensor(v) else v) for k, v in t.items()}
                          for t in targets])
        check('SeaDronesSee 真实数据 前向/损失/反向/eval', True, f'loss={float(loss2):.3f}')
        del cfg2, model2, crit2
    except Exception as e:
        check('E) 真实数据验证', False, repr(e))
        import traceback
        traceback.print_exc()

# ---- 汇总 ----
print('\n===== 汇总 =====', flush=True)
n_pass = sum(1 for _, ok, _ in RESULTS if ok)
n_fail = sum(1 for _, ok, _ in RESULTS if not ok)
print(f'PASS {n_pass} / FAIL {n_fail} / 总计 {len(RESULTS)}', flush=True)
for name, ok, detail in RESULTS:
    if not ok:
        print(f'  FAIL -> {name} | {detail}', flush=True)
print('VERIFY-DONE', flush=True)
