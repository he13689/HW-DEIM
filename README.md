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

训练超参、消融开关（use_hyper_graph / use_encover / use_mwhl / mwhl_strict）  
均在配置文件顶部注释中说明。

## 6. 关于 Windows 下的稳定性（重要）

作者在 Windows 上长跑时遇到 DataLoader worker 的 **spawn 偶发死锁/C++ 访问违规**  
（`0xC0000005`），这与模型无关，是 Windows 多进程 + 大 Mosaic 增强的已知问题。  
若你的机器也是 Windows 且遇到训练卡住：

- 方案 A（推荐）：在 Linux 上训练（无此问题）；
- 方案 B：把训练命令加上 `-u train_dataloader.num_workers=0 val_dataloader.num_workers=0`  
  （单进程加载，稳定但慢约 10~20%）；
- 方案 C：降低 batch size 或关闭 Mosaic 减轻内存压力。

程序包默认 `num_workers=4`（V1 在作者本机用此配置完整跑通 100 轮）。

## 7. 结构核对依据（论文原文）

- §3 L199-201：MWHL 把三层特征 resize 到相同最小尺度 `R^{C×W_n×H_n}` 后作为 HGE 输入；
- §3 L188：HGE 取代 CCFF 的 upsampling path（故无 PAN）；
- §3.3 L256：f3/f4/f5 reshape 到同尺寸 → concat → 1×1 → split 三分支 → Y_hg；
- 式(3)：`ResB_{1×1}` → 采用 mwhl_paper_strict.py 的 1×1 残差块。
