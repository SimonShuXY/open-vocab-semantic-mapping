"""公开数据集统一适配层（路线 A 离线场景图与多模态检索适配）。"""

from .base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
    ReferQuerySample,
    SparseLiDARSimulator,
    depth_to_local_points,
)
from .matterport3d import Matterport3DAdapter
from .replica import ReplicaAdapter
from .s3dis import S3DISAdapter
from .scannet import ScanNetAdapter
from .synthetic import SyntheticIndoorDataset


def create_dataset_adapter(dataset_cfg: dict) -> BaseDatasetAdapter:
    """根据配置字典中的 `name` 字段实例化对应公开数据集适配器。"""
    name = str(dataset_cfg.get("name", "synthetic")).lower()
    root_dir = str(dataset_cfg.get("root_dir", ""))
    scene_id = str(dataset_cfg.get("scene_id", "default_scene"))
    frame_stride = int(dataset_cfg.get("frame_stride", 1))
    max_frames = dataset_cfg.get("max_frames")

    if name == "scannet":
        return ScanNetAdapter(
            scene_dir=root_dir,
            scene_id=scene_id,
            frame_stride=frame_stride,
            max_frames=max_frames,
            refer_annotations_path=dataset_cfg.get("refer_annotations_path"),
            label_map_path=dataset_cfg.get("label_map_path"),
        )
    if name == "replica":
        return ReplicaAdapter(
            scene_dir=root_dir,
            scene_id=scene_id,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )
    if name == "matterport3d":
        return Matterport3DAdapter(
            scene_dir=root_dir,
            scene_id=scene_id,
            frame_stride=frame_stride,
            max_frames=max_frames,
        )
    if name == "s3dis":
        return S3DISAdapter(area_or_room_dir=root_dir, scene_id=scene_id)
    if name == "synthetic":
        return SyntheticIndoorDataset(scene_id=scene_id)

    raise ValueError(
        f"不支持的数据集名称 '{name}'，可选: scannet, replica, matterport3d, s3dis, synthetic"
    )


__all__ = [
    "BaseDatasetAdapter",
    "FramePacket",
    "GlobalScenePacket",
    "Matterport3DAdapter",
    "ReferQuerySample",
    "ReplicaAdapter",
    "S3DISAdapter",
    "ScanNetAdapter",
    "SparseLiDARSimulator",
    "SyntheticIndoorDataset",
    "create_dataset_adapter",
    "depth_to_local_points",
]
