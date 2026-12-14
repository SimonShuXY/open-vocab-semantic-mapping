"""路线 B 统一流式数据集适配子包。

所有适配器遵循“在线建图阶段物理隔离全局点云”的契约：
- 建图阶段仅通过 `iter_frames()` 逐帧获取 `FramePacket`（单帧 RGB + 单帧局部点云 + 位姿）；
- 全局真值点云与标注仅在 `load_eval_ground_truth()` 中供离线评测器使用。
"""

from __future__ import annotations

from typing import Optional

from .base import (
    EvaluationGroundTruth,
    FramePacket,
    OnlineDatasetAdapter,
    SparseLiDARSimulator,
    SyntheticAdjacentChairsDataset,
    depth_to_local_pointcloud,
)
from .lidar_datasets import NuScenesMiniOnlineAdapter, SemanticKITTIOnlineAdapter
from .replica import ReplicaOnlineAdapter
from .scannet import ScanNetOnlineAdapter


def build_online_dataset(
    name: str,
    scene_dir: str = "",
    depth_scale: float = 1000.0,
    depth_pixel_stride: int = 2,
    simulate_sparse_beams: Optional[int] = None,
) -> OnlineDatasetAdapter:
    """工厂函数：按名称实例化对应的流式公开数据集适配器。"""
    key = name.strip().lower()
    sparse_sim = (
        SparseLiDARSimulator(num_beams=simulate_sparse_beams)
        if simulate_sparse_beams is not None
        else None
    )
    if key == "synthetic":
        return SyntheticAdjacentChairsDataset(sparse_simulator=sparse_sim)
    if key == "scannet":
        return ScanNetOnlineAdapter(
            scene_dir=scene_dir,
            depth_scale=depth_scale,
            pixel_stride=depth_pixel_stride,
            sparse_simulator=sparse_sim,
        )
    if key == "replica":
        return ReplicaOnlineAdapter(
            scene_dir=scene_dir,
            depth_scale=depth_scale,
            pixel_stride=depth_pixel_stride,
            sparse_simulator=sparse_sim,
        )
    if key == "semantickitti":
        return SemanticKITTIOnlineAdapter(sequence_dir=scene_dir)
    if key == "nuscenes":
        return NuScenesMiniOnlineAdapter(dataroot=scene_dir)
    raise ValueError(
        f"不支持的数据集类型 '{name}'，可选: synthetic / scannet / replica / semantickitti / nuscenes"
    )


__all__ = [
    "EvaluationGroundTruth",
    "FramePacket",
    "NuScenesMiniOnlineAdapter",
    "OnlineDatasetAdapter",
    "ReplicaOnlineAdapter",
    "ScanNetOnlineAdapter",
    "SemanticKITTIOnlineAdapter",
    "SparseLiDARSimulator",
    "SyntheticAdjacentChairsDataset",
    "build_online_dataset",
    "depth_to_local_pointcloud",
]
