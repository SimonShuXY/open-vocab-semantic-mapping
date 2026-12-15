"""路线 B（在线单帧点云增量建图）专属配置结构与 YAML/JSON 加载器。

与 v1 的 `semantic_map/config.py` 完全解耦，保证路线 B 在独立分支演进时
不影响原始实习基线代码的任何配置约定。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


DEFAULT_ONLINE_NAME_TO_VALUE: Dict[str, int] = {
    "background": 0,
    "floor": 1,
    "wall": 2,
    "desk": 3,
    "chair": 4,
    "table": 5,
    "sofa": 6,
    "cabinet": 7,
    "door": 8,
    "people": 9,
}


@dataclass
class OnlineDatasetConfig:
    """流式公开数据集读取配置（仅输出单帧点云与单帧 RGB）。"""

    name: str = "synthetic"
    scene_dir: str = "./data/scannet/scene0000_00"
    frame_stride: int = 1
    max_frames: Optional[int] = None
    depth_scale: float = 1000.0
    depth_pixel_stride: int = 2
    simulate_sparse_beams: Optional[int] = None


@dataclass
class OnlinePerceptionConfig:
    """无标签粘连的在线 2D 实例分割前端配置。"""

    backend: str = "synthetic"  # synthetic | cached | hf_grounding_sam | yolo_world_sam
    dino_model_id: str = "IDEA-Research/grounding-dino-tiny"
    sam_model_id: str = "facebook/sam2.1-hiera-small"
    yolo_world_weights: str = "yolov8s-worldv2.pt"
    mask_cache_dir: Optional[str] = None
    box_threshold: float = 0.35
    text_threshold: float = 0.30
    nms_iou_threshold: float = 0.50
    mask_nms_iou_threshold: float = 0.65
    device: str = "auto"
    use_fp16: bool = True


@dataclass
class OnlineKeyframeConfig:
    """在线关键帧位姿变化触发阈值。"""

    trans_threshold: float = 0.15
    rot_threshold_deg: float = 5.0


@dataclass
class FrameCleanerConfig:
    """Stage B2：单帧前置地面剥离与边缘飞点过滤参数。"""

    min_range: float = 0.3
    max_range: float = 4.5
    enable_ground_removal: bool = True
    ground_ransac_dist: float = 0.04
    ground_ransac_iters: int = 150
    ground_normal_cos_thresh: float = 0.90
    ground_z_percentile: float = 25.0
    mask_erosion_px: int = 3
    depth_mad_scale: float = 3.5
    depth_min_tol: float = 0.35
    cluster_voxel_size: float = 0.08
    min_obs_points: int = 25
    border_margin_px: int = 8


@dataclass
class DualLayerMapConfig:
    """Stage B3：稀疏背景体素图（含 Raycasting）与上层独立实例体素配置。"""

    bg_voxel_size: float = 0.05
    instance_voxel_size: float = 0.03
    enable_raycasting: bool = True
    raycast_max_rays: int = 400
    raycast_hit_log_odds: float = 0.85
    raycast_miss_log_odds: float = -0.45
    maintenance_interval: int = 15
    merge_voxel_overlap_thresh: float = 0.55
    split_min_cluster_voxels: int = 25


@dataclass
class AssociationConfig:
    """Stage B4：多线索匈牙利匹配与三重防粘连护栏参数。"""

    weight_geo: float = 0.55
    weight_vis: float = 0.25
    weight_sem: float = 0.20
    voxel_neighbor_dilation: int = 1
    min_match_score: float = 0.30
    enable_cannot_link: bool = True
    cannot_link_max_mask_iou: float = 0.10
    cannot_link_min_votes: int = 2
    max_volume_growth_ratio: float = 1.85


@dataclass
class LifecycleConfig:
    """Stage B5：加权贝叶斯语义更新与三态生命周期管理参数。"""

    depth_decay_alpha: float = 0.25
    border_truncated_weight: float = 0.40
    confirm_min_obs: int = 3
    confirm_min_voxels: int = 20
    confirm_min_parallax: float = 0.08
    prune_tentative_age: int = 10
    dynamic_free_ratio_thresh: float = 0.55


@dataclass
class OnlineSemanticsConfig:
    """在线建图语义类别字典与背景/动态类别划分。"""

    name_to_value: Dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_ONLINE_NAME_TO_VALUE)
    )
    background_labels: List[int] = field(default_factory=lambda: [0, 1, 2])
    dynamic_labels: List[int] = field(default_factory=lambda: [9])

    @property
    def value_to_name(self) -> Dict[int, str]:
        return {v: k for k, v in self.name_to_value.items()}

    @property
    def foreground_classes(self) -> List[str]:
        bg = set(self.background_labels)
        return [name for name, val in self.name_to_value.items() if val not in bg]


@dataclass
class OnlineOutputConfig:
    """在线建图产物导出配置。"""

    result_dir: str = "./outputs/online_run"
    save_ply: bool = True
    save_object_info: bool = True
    save_metrics: bool = True
    enable_rerun_log: bool = False


@dataclass
class OnlineMappingConfig:
    """路线 B 顶层总配置对象。"""

    dataset: OnlineDatasetConfig = field(default_factory=OnlineDatasetConfig)
    perception: OnlinePerceptionConfig = field(default_factory=OnlinePerceptionConfig)
    keyframe: OnlineKeyframeConfig = field(default_factory=OnlineKeyframeConfig)
    cleaner: FrameCleanerConfig = field(default_factory=FrameCleanerConfig)
    map: DualLayerMapConfig = field(default_factory=DualLayerMapConfig)
    association: AssociationConfig = field(default_factory=AssociationConfig)
    lifecycle: LifecycleConfig = field(default_factory=LifecycleConfig)
    semantics: OnlineSemanticsConfig = field(default_factory=OnlineSemanticsConfig)
    output: OnlineOutputConfig = field(default_factory=OnlineOutputConfig)


def _merge_dict_to_dataclass(instance: Any, overrides: Dict[str, Any]) -> Any:
    for key, val in overrides.items():
        if not hasattr(instance, key):
            raise KeyError(f"在线配置包含未知字段: '{key}'")
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(val, dict):
            _merge_dict_to_dataclass(current, val)
        else:
            setattr(instance, key, val)
    return instance


def load_online_config(config_path: Optional[str] = None) -> OnlineMappingConfig:
    """从 YAML 或 JSON 文件加载路线 B 配置；未提供路径时返回默认值。"""
    cfg = OnlineMappingConfig()
    if config_path is None:
        return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"在线配置文件不存在: {config_path}")

    raw_text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix == ".json":
        raw_dict = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("读取 YAML 配置需要安装 PyYAML: pip install PyYAML") from exc
        raw_dict = yaml.safe_load(raw_text) or {}
    else:
        raise ValueError(f"不支持的配置后缀 '{suffix}'，请使用 .yaml 或 .json")

    if not isinstance(raw_dict, dict):
        raise ValueError("在线配置文件根节点必须为映射对象")
    return _merge_dict_to_dataclass(cfg, raw_dict)
