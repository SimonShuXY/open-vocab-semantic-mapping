#!/usr/bin/env python3
"""路线 A（离线全局点云深度语义建图与 3D 场景图）统一开发与运行 CLI 入口。

使用示例：
1) 零数据下载、无 GPU 端到端冒烟验证（使用内置双房间合成场景）：
    python3 scripts/run_offline_pipeline.py --synthetic --query "the monitor on top of the desk"

2) 基于真实公开数据集（如 ScanNet / Replica / Matterport3D）完整运行：
    python3 scripts/run_offline_pipeline.py --config configs/track_a_offline_sg.yaml

3) 从已缓存的 Stage A3 产物断点续跑 Stage A4 和 Stage A5（调参无需重跑分割模型）：
    python3 scripts/run_offline_pipeline.py --config configs/track_a_offline_sg.yaml \
        --from-stage stage4_scene_graph --to-stage stage5_retrieval
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_map.offline.pipeline import OfflineSceneGraphPipeline, STAGE_ORDER


def _load_raw_config(config_path: str) -> Dict[str, object]:
    """加载 YAML 或 JSON 原始配置字典。"""
    path = Path(config_path)
    text = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        return json.loads(text)
    try:
        import yaml
    except ImportError as exc:
        raise ImportError(
            "加载 YAML 配置文件需要 PyYAML（pip install PyYAML），或使用 --synthetic / JSON 配置。"
        ) from exc
    return yaml.safe_load(text) or {}


def _build_synthetic_default_config(output_dir: str) -> Dict[str, object]:
    """构造用于合成场景一键端到端冒烟测试的默认配置（零外部依赖）。"""
    return {
        "experiment": {
            "name": "track_a_synthetic_smoke",
            "output_dir": output_dir,
            "use_cache": True,
            "headless": True,
        },
        "dataset": {"name": "synthetic", "scene_id": "synthetic_two_room_01"},
        "perception": {
            "backend": "mock",
            "feature_backend": "mock",
            "min_mask_area_px": 25,
        },
        "stage1_geometry": {
            "voxel_size": 0.0,
            "ground_normal_cos_thresh": 0.92,
            "ground_dist_thresh": 0.04,
            "ground_ransac_iters": 300,
            "extract_ceiling": True,
            "wall_nz_max": 0.25,
            "wall_dist_thresh": 0.05,
            "wall_min_inliers": 120,
            "wall_max_planes": 8,
            "superpoint_k_neighbors": 14,
            "superpoint_spatial_radius": 0.16,
            "superpoint_normal_angle_deg": 45.0,
            "superpoint_color_thresh": 0.18,
            "superpoint_min_points": 20,
        },
        "stage2_visibility": {
            "splat_radius_px": 2,
            "depth_tolerance_m": 0.12,
            "min_depth_m": 0.20,
            "max_depth_m": 10.0,
            "mask_erosion_px": 1,
            "min_superpoint_cover_ratio": 0.25,
            "affinity_merge_threshold": 0.30,
            "cannot_link_penalty": 0.60,
            "min_object_points": 30,
        },
        "stage3_enrichment": {
            "top_k_views": 3,
            "enable_vlm": False,
            "context_crop_scale": 1.5,
        },
        "stage4_scene_graph": {
            "room_grid_resolution": 0.10,
            "room_min_area_m2": 2.0,
            "room_erosion_radius_m": 0.55,
            "support_z_gap_m": 0.10,
            "support_xy_overlap_ratio": 0.45,
            "near_surface_dist_m": 0.80,
            "wall_attach_dist_m": 0.20,
            "enable_vlm_relation_verify": False,
            "save_som_images": True,
        },
        "stage5_retrieval": {"visual_weight": 0.50, "default_top_k": 3},
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="路线 A：离线全局点云深度语义建图与 3D 场景图流水线运行工具"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/track_a_offline_sg.yaml",
        help="配置文件路径（.yaml 或 .json）",
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="使用内置双房间合成场景 + Mock 感知后端快速跑通全流水线（无需 GPU 与数据下载）",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="覆盖输出目录路径",
    )
    parser.add_argument(
        "--from-stage",
        type=str,
        default="stage1_geometry",
        choices=STAGE_ORDER,
        help="流水线起始阶段（支持从缓存断点续跑）",
    )
    parser.add_argument(
        "--to-stage",
        type=str,
        default="stage5_retrieval",
        choices=STAGE_ORDER,
        help="流水线终止阶段",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="可选：构建完成后立即运行一条空间指代/多模态查询测试",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.synthetic:
        out_dir = args.output_dir or "./outputs/track_a/synthetic_smoke"
        cfg = _build_synthetic_default_config(out_dir)
    else:
        cfg = _load_raw_config(args.config)
        if args.output_dir:
            cfg.setdefault("experiment", {})["output_dir"] = args.output_dir

    pipeline = OfflineSceneGraphPipeline(cfg)
    sg, retriever, summary = pipeline.run(
        from_stage=args.from_stage, to_stage=args.to_stage
    )
    print("\n=== 路线 A 流水线执行摘要 ===")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

    if args.query and retriever is not None:
        print(f"\n=== 多模态空间指代检索测试: '{args.query}' ===")
        hits = retriever.query_spatial_referring(args.query, top_k=3)
        for rank, res in enumerate(hits, start=1):
            print(
                f"  Top{rank}: node#{res.node_id} [{res.category}] (room={res.room_id}, "
                f"score={res.score:.4f}) -> {res.reason} | centroid={[round(v, 2) for v in res.centroid]}"
            )


if __name__ == "__main__":
    main()
