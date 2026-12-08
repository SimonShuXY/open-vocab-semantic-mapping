#!/usr/bin/env python3
"""三维开放词汇语义建图主入口脚本。

运行示例：
    python scripts/build_semantic_map.py --config configs/robot_d1.yaml
    python scripts/build_semantic_map.py --config configs/robot_d1.yaml --no-vis

执行流水线：
1. 读取统一 YAML/JSON 配置（支持命令行参数临时覆盖关键路径）；
2. 预加载 GroundingDINO + SAM 模型并初始化相机内外参 `CameraRig`；
3. 运行 `MapBuilder.fuse_semantics_to_pointcloud()` 完成关键帧分割、鱼眼投影与多视角投票；
4. 保存带语义标签的二进制点云 `semanticply.ply`；
5. 对目标前景类别做 3D DBSCAN 实例提取、Top-K 最佳观测视角归档并导出 `objectInfo.json`；
6. 可选启动 Open3D 窗口可视化全局语义点云及所有目标 3D 包围盒。
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# 确保直接从项目根目录运行该脚本时可找到 semantic_map 包
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_map.config import ProjectConfig, load_config
from semantic_map.mapping.camera_model import CameraRig
from semantic_map.mapping.instance_extractor import extract_all_bboxes, extract_instances
from semantic_map.mapping.map_builder import MapBuilder, save_semantic_ply
from semantic_map.perception.grounded_sam import GroundedSAMSegmenter


def safe_clean_directory(folder_path: str) -> None:
    """安全清空指定输出目录（防止误删根目录或当前工作目录）。"""
    target = Path(folder_path).resolve()
    if target == target.parent or target == PROJECT_ROOT:
        raise ValueError(f"拒绝清理高危目录: {target}")
    if target.exists() and target.is_dir():
        shutil.rmtree(target)
        print(f"[BuildMap] 已清理历史输出目录: {target}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数，支持通过配置文件加载并按需覆盖关键字段。"""
    parser = argparse.ArgumentParser(
        description="基于 Grounded-SAM 与多视角融合的三维语义建图主程序"
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/robot_d1.yaml",
        help="YAML 或 JSON 配置文件路径（默认: configs/robot_d1.yaml）",
    )
    parser.add_argument("--pcd-path", type=str, default=None, help="覆盖全局点云路径")
    parser.add_argument("--pose-dir", type=str, default=None, help="覆盖位姿目录路径")
    parser.add_argument(
        "--left-image-dir", type=str, default=None, help="覆盖左侧相机图像目录"
    )
    parser.add_argument(
        "--right-image-dir", type=str, default=None, help="覆盖右侧相机图像目录"
    )
    parser.add_argument(
        "--calibration-path", type=str, default=None, help="覆盖相机标定文件路径"
    )
    parser.add_argument(
        "--output-mask-dir", type=str, default=None, help="覆盖 2D 掩码缓存目录"
    )
    parser.add_argument(
        "--output-result-dir", type=str, default=None, help="覆盖语义地图结果输出目录"
    )
    parser.add_argument(
        "--device", type=str, default=None, help="覆盖推理设备，如 cuda:0 或 cpu"
    )
    parser.add_argument(
        "--no-vis", action="store_true", help="禁用建图完成后的 Open3D 可视化窗口"
    )
    return parser.parse_args()


def apply_cli_overrides(cfg: ProjectConfig, args: argparse.Namespace) -> ProjectConfig:
    """将非空的命令行参数覆盖到配置对象中。"""
    if args.pcd_path:
        cfg.data.pointcloud_path = args.pcd_path
    if args.pose_dir:
        cfg.data.pose_dir = args.pose_dir
    if args.left_image_dir:
        cfg.data.left_image_dir = args.left_image_dir
    if args.right_image_dir:
        cfg.data.right_image_dir = args.right_image_dir
    if args.calibration_path:
        cfg.data.calibration_path = args.calibration_path
    if args.output_mask_dir:
        cfg.data.output_mask_dir = args.output_mask_dir
    if args.output_result_dir:
        cfg.data.output_result_dir = args.output_result_dir
    if args.device:
        cfg.model.device = args.device
    if args.no_vis:
        cfg.mapping.visualize = False
    return cfg


def build_semantic_map(cfg: ProjectConfig) -> None:
    """执行完整语义建图与实例导出流水线。"""
    import open3d as o3d

    # 1) 可选清理历史中间目录与结果目录
    if cfg.data.clean_output_dirs:
        safe_clean_directory(cfg.data.output_mask_dir)
        safe_clean_directory(cfg.data.output_result_dir)

    # 2) 初始化分割模型与相机几何投影器
    segmenter = GroundedSAMSegmenter(cfg.model)
    camera_rig = CameraRig.from_calibration_file(cfg.camera, cfg.data.calibration_path)

    # 3) 执行多视角点云语义融合并保存二进制 PLY
    map_builder = MapBuilder(cfg=cfg, segmenter=segmenter, camera_rig=camera_rig)
    points, semantics, frame2info = map_builder.fuse_semantics_to_pointcloud()
    ply_path = save_semantic_ply(
        points, semantics, output_dir=cfg.data.output_result_dir
    )
    print(f"[BuildMap] 已保存语义点云至: {ply_path}")

    # 4) 按前景类别提取 3D 实例包围盒并筛选 Top-K 最佳观测视角
    excluded_inst = set(cfg.semantics.instance_exclude_values)
    value_to_name = cfg.semantics.value_to_name
    all_kinds_list = []
    all_boxes = []

    for name, value in cfg.semantics.name_to_value.items():
        if value in excluded_inst:
            continue
        print(f"[BuildMap] 正在提取前景类别实例: {name} (label={value})")
        bboxes = extract_all_bboxes(
            points=points,
            semantics=semantics,
            target_label=value,
            eps=cfg.mapping.instance_dbscan_eps,
            min_points=cfg.mapping.instance_dbscan_min_points,
        )
        data_list, _ = extract_instances(
            label=value,
            obj_class=value_to_name[value],
            bboxes=bboxes,
            output_result_dir=cfg.data.output_result_dir,
            mask_output_dir=cfg.data.output_mask_dir,
            pose_dir=cfg.data.pose_dir,
            calibration_path=cfg.data.calibration_path,
            camera_rig=camera_rig,
            frame2info=frame2info,
            top_k=cfg.mapping.representative_top_k,
        )
        all_kinds_list.append(data_list)
        all_boxes.append(bboxes)

    # 5) 导出实例语义索引文件 objectInfo.json
    json_path = Path(cfg.data.output_result_dir) / "objectInfo.json"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(all_kinds_list, indent=4, ensure_ascii=False), encoding="utf-8"
    )
    print(f"[BuildMap] 已保存实例索引至: {json_path}")

    # 6) 可选 Open3D 交互式可视化：语义着色点云 + 坐标轴 + 红色 3D AABB 线框
    if cfg.mapping.visualize:
        max_lbl = max(1, int(semantics.max()))
        cmap = plt.get_cmap("tab20c", max_lbl + 1)
        colors = cmap(semantics)[:, :3]

        pcd_sem = o3d.geometry.PointCloud()
        pcd_sem.points = o3d.utility.Vector3dVector(points)
        pcd_sem.colors = o3d.utility.Vector3dVector(colors)
        axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)

        geometries = [pcd_sem, axes]
        for bboxes in all_boxes:
            for box in bboxes:
                aabb = box["aabb"]
                aabb.color = (1.0, 0.0, 0.0)
                geometries.append(aabb)

        o3d.visualization.draw_geometries(
            geometries,
            window_name="Open-Vocabulary 3D Semantic Map",
            width=1024,
            height=768,
        )


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    cfg = apply_cli_overrides(cfg, args)
    build_semantic_map(cfg)


if __name__ == "__main__":
    main()
