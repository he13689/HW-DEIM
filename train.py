"""
HM-DEIM V2 训练入口（论文结构：无 PAN + MWHL-Fuse 20×20 + EnCover）。

用法（Linux / Windows 通用，标准 Python 环境）：
    python train.py -c configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml \
        --use-amp --seed=0

多卡：
    torchrun --nproc_per_node=4 train.py -c <config> --use-amp --seed=0

说明：
  - 本文件只做一件事：注册 HMDEIMEncoderV2 后调用 DEIM 官方 solver。
  - 模型定义见 engine/deim/hmdeim_encoder_v2.py；MWHL 见 engine/deim/mwhl_paper_strict.py。
  - 数据与输出目录在配置文件中指定（默认 SeaDronesSee，输出 outputs/hmdeim_v2_paper_seadronessee_100e）。
"""
import argparse

from engine.misc import dist_utils
from engine.core import YAMLConfig, yaml_utils
from engine.solver import TASKS

# 注册 HMDEIMEncoderV2（@register 生效），使配置里的 `encoder: HMDEIMEncoderV2` 可解析。
from engine.deim.hmdeim_encoder_v2 import HMDEIMEncoderV2  # noqa: F401


def main(args) -> None:
    dist_utils.setup_distributed(args.print_rank, args.print_method, seed=args.seed)
    assert not all([args.tuning, args.resume]), \
        'Only support from_scratch or resume or tuning at one time'

    update_dict = yaml_utils.parse_cli(args.update)
    update_dict.update({k: v for k, v in args.__dict__.items()
                        if k not in ['update', ] and v is not None})
    cfg = YAMLConfig(args.config, **update_dict)

    if args.resume or args.tuning:
        if 'HGNetv2' in cfg.yaml_cfg:
            cfg.yaml_cfg['HGNetv2']['pretrained'] = False

    solver = TASKS[cfg.yaml_cfg['task']](cfg)
    if args.test_only:
        solver.val()
    else:
        solver.fit()
    dist_utils.cleanup()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('-c', '--config', type=str,
                        default='configs/deim_dfine/hmdeim_v2_paper_hgnetv2_l_seadronessee.yml')
    parser.add_argument('-r', '--resume', type=str, help='resume from checkpoint')
    parser.add_argument('-t', '--tuning', type=str, help='tuning from checkpoint')
    parser.add_argument('-d', '--device', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, help='exp reproducibility')
    parser.add_argument('--use-amp', default=True, action='store_true')
    parser.add_argument('--output-dir', type=str, default=None)
    parser.add_argument('--summary-dir', type=str)
    parser.add_argument('--test-only', action='store_true', default=False)
    parser.add_argument('-u', '--update', nargs='+', help='update yaml config')
    parser.add_argument('--print-method', type=str, default='builtin')
    parser.add_argument('--print-rank', type=int, default=0)
    parser.add_argument('--local-rank', type=int)
    main(parser.parse_args())
