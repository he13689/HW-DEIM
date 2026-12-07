# HM-DEIM V2 —— 论文结构实现（可直接运行程序包）

本包是论文《Enhanced DEIM Framework with Hyper Graph and Wavelet-Guided Downsampling  
for Maritime Object Detection》方法的 **V2 实现**

---

## 1. 环境依赖

```bash
pip install -r requirements.txt
```

关键版本（在作者本机验证通过）：Python 3.10+、PyTorch 2.6+、CUDA 12.1+、  
PyWavelets（MWHL 的小波分解依赖）、pycocotools（faster-coco-eval 会用到）、scipy。

CPU 也可运行（验证脚本走 CPU），正式训练建议 GPU（显存 ≥ 12GB）。

## 2. 包结构

```
HWDEIM_v2_package/
├── train.py                    # 训练入口（注册 V2 编码器）
├── verify.py                   # 结构验证（CPU，无需 GPU/无需数据也能跑 A~D 段）
├── requirements.txt            # 依赖
├── configs/                    # 全部配置（V2 论文超参配置为默认）
│   └── deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml
├── engine/                     # 核心框架（含 V2 新模块）
│   └── deim/hmdeim_encoder_v2.py     # ★ V2 编码器（无 PAN + MWHL-Fuse 20×20）
│   └── deim/mwhl_paper_strict.py     # ★ MWHL 论文式(3) ResB_{1×1} 严格版
├── weights/                    # HGNetv2 预训练权重（B2/B4）
└── datasets/seadronessee/
    ├── annotations/            # COCO 标注（train/val/test.json 已附带）
    ├── train/                  # ★ 需自行放入训练图片（见第 3 节）
    └── valid/                  # ★ 需自行放入验证图片
```

## 3. 数据准备（重要）

本包附带 **COCO 标注 JSON**（`datasets/seadronessee/annotations/`），但**不含图片**  
（约 17GB，需自行准备 SeaDronesSee ODV2 数据集）。

请把图片放到：

```
datasets/seadronessee/train/     ← 训练图片（7323 张，文件名需与 train.json 一致）
datasets/seadronessee/valid/     ← 验证图片（2078 张，文件名需与 val.json 一致）
```

若用其它数据集，修改 `configs/dataset/seadronessee_data.yml` 的 `img_folder` / `ann_file`  
及 `num_classes` 即可。

## 4. 验证（建议先跑，确认结构无误）

```bash
python verify.py
```

无需 GPU；若未放图片，E 段（真实数据前向）自动跳过，A~D 段仍会完整验证。  
预期输出 `PASS 33 / FAIL 0`（放图片后）或 `PASS 29 / FAIL 0`（未放图片，E 段 4 项跳过）。

验证内容包括：无 PAN、Fuse 内 2 个 MWHL 无 upsample、Fuse/Y_hg 输出 20×20、  
FPN 三尺度 [80,40,20]、固定 640、参数量 31.49M、AMP 前向等。

## 5. 训练

单卡（论文超参：100 epoch、lr 5e-5/2e-5、wd 1e-4、bs 8、固定 640）：

```bash
python train.py -c configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml \
    --use-amp --seed=0
```

多卡：

```bash
torchrun --nproc_per_node=4 train.py \
    -c configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml \
    --use-amp --seed=0
```

中断续训：

```bash
python train.py -c configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml \
    -r outputs/hmdeim_v2_paper_seadronessee_100e/last.pth --use-amp
```

验证（只跑评估）：

```bash
python train.py -c configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml \
    -r outputs/hmdeim_v2_paper_seadronessee_100e/best_stg1.pth --test-only
```
