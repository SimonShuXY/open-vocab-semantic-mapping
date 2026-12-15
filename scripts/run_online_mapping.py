#!/usr/bin/env python3
"""路线 B：在线单帧点云增量精准语义建图一键开发与验证 Pipeline 入口。

运行示例：
1) 本地零依赖端到端压测（内置“紧邻双椅 6cm + 动态行人”合成场景 + 自动评测）：
   python3 scripts/run_online_mapping.py --dataset synthetic --segmenter synthetic --evaluate

2) 在 ScanNet v2（Colab / 远程 4090 & 5090）上运行并开启 2D 掩码缓存与评测：
   python3 scripts/run_online_mapping.py \\
     --config configs/online_scannet.yaml \\
     --scene-dir ./data/scannet/scene0000_00 \\
     --evaluate

3) 在 ScanNet 上开启室内 32 线虚拟稀疏 LiDAR 仿真模式压测稀疏单帧建图：
   python3 scripts/run_online_mapping.py \\
     --config configs/online_scannet.yaml \\
     --simulate-sparse-beams 32 \\
     --evaluate
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_map.datasets import build_online_dataset
from semantic_map.eval import evaluate_semantic_and_instance_map
from semantic_map.online import OnlineSemanticMapper, load_online_config
from semantic_map.perception.online_segmenter import build_online_segmenter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="路线 B：在线单帧点云增量精准语义建图与评测流水线"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="YAML/JSON 在线配置文件路径（留空使用内置默认配置）",
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        choices=["synthetic", "scannet", "replica", "semantickitti", "nuscenes"],
        help="覆盖数据集类型",
    )
    parser.add_argument("--scene-dir", type=str, default=None, help="覆盖公开数据集场景目录")
    parser.add_argument(
        "--segmenter",
        type=str,
        default=None,
        choices=["synthetic", "cached", "hf_grounding_sam", "yolo_world_sam"],
        help="覆盖 2D 实例分割前端类型",
    )
    parser.add_argument(
        "--mask-cache-dir", type=str, default=None, help="覆盖 2D 掩码 .npz 缓存目录"
    )
    parser.add_argument(
        "--simulate-sparse-beams",
        type=int,
        default=None,
        help="开启室内虚拟稀疏 LiDAR 重采样线束数（如 16 / 32 / 64）",
    )
    parser.add_argument("--frame-stride", type=int, default=None, help="帧采样步长")
    parser.add_argument("--max-frames", type=int, default=None, help="最大读取帧数")
    parser.add_argument("--output-dir", type=str, default=None, help="建图与评测产物输出目录")
    parser.add_argument(
        "--evaluate",
        action="store_true",
        help="建图结束后加载场景真值并运行 3D mIoU / AP@25 / AP@50 / 粘连率定量评测",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_online_config(args.config)

    # 应用命令行覆盖参数
    if args.dataset is not None:
        cfg.dataset.name = args.dataset
    if args.scene_dir is not None:
        cfg.dataset.scene_dir = args.scene_dir
    if args.segmenter is not None:
        cfg.perception.backend = args.segmenter
    if args.mask_cache_dir is not None:
        cfg.perception.mask_cache_dir = args.mask_cache_dir
    if args.simulate_sparse_beams is not None:
        cfg.dataset.simulate_sparse_beams = args.simulate_sparse_beams
    if args.frame_stride is not None:
        cfg.dataset.frame_stride = args.frame_stride
    if args.max_frames is not None:
        cfg.dataset.max_frames = args.max_frames
    if args.output_dir is not None:
        cfg.output.result_dir = args.output_dir

    # 1) 构建严格流式数据集与无标签粘连 2D 实例分割器
    dataset = build_online_dataset(
        name=cfg.dataset.name,
        scene_dir=cfg.dataset.scene_dir,
        depth_scale=cfg.dataset.depth_scale,
        depth_pixel_stride=cfg.dataset.depth_pixel_stride,
        simulate_sparse_beams=cfg.dataset.simulate_sparse_beams,
    )
    segmenter = build_online_segmenter(
        perception_cfg=cfg.perception,
        semantics_cfg=cfg.semantics,
        border_margin_px=cfg.cleaner.border_margin_px,
    )

    # 2) 运行全流程单帧在线增量建图（零全局点云依赖）
    mapper = OnlineSemanticMapper(cfg=cfg, segmenter=segmenter)
    stats = mapper.run_dataset(dataset)
    exported = mapper.export_outputs()

    print("\n================ 路线 B 在线建图运行统计 ================")
    print(json.dumps(stats.to_dict(), indent=2, ensure_ascii=False))
    print("导出产物:", exported)

    # 3) 可选离线量化评测（仅评测器读取 GT，建图过程完全不可见）
    if args.evaluate:
        gt = dataset.load_eval_ground_truth(
            target_name_to_value=cfg.semantics.name_to_value,
            background_labels=cfg.semantics.background_labels,
        )
        if gt is None:
            print("[Eval] 当前数据集未提供离线评测真值，跳过定量评测。")
            return
        pts, sems, insts = mapper.dual_map.export_pointcloud_arrays()
        report = evaluate_semantic_and_instance_map(
            pred_points=pts,
            pred_semantics=sems,
            pred_instances=insts,
            gt=gt,
        )
        print("\n================ 路线 B 3D 量化评测报告 ================")
        print(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
        eval_path = Path(cfg.output.result_dir) / "eval_report.json"
        eval_path.write_text(
            json.dumps(report.to_dict(), indent=4, ensure_ascii=False), encoding="utf-8"
        )


if __name__ == "__main__":
    main()
