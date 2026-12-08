"""全局配置数据结构与 YAML/JSON 加载模块。

该模块使用 Python dataclass 统一管理模型、数据路径、相机标定外参、
建图超参数、语义类别字典与查询客户端配置，消除散落在代码各处的硬编码常量。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


# 默认预设室内场景类别映射表（对应机器人真机场景）
DEFAULT_NAME_TO_VALUE: Dict[str, int] = {
    "background": 0,
    "floor": 1,
    "wall": 2,
    "desk": 3,
    "chair": 4,
    "red fire box": 5,
    "television": 6,
    "black cabinet": 7,
    "door": 8,
    "people": 9,
}


@dataclass
class ModelConfig:
    """2D 开放词汇检测与分割模型（GroundingDINO + SAM）配置。"""

    dino_config: str = (
        "./third_party/Grounded-Segment-Anything/GroundingDINO/"
        "groundingdino/config/GroundingDINO_SwinT_OGC.py"
    )
    dino_checkpoint: str = "./checkpoints/groundingdino_swint_ogc.pth"
    sam_version: str = "vit_h"
    sam_checkpoint: str = "./checkpoints/sam_vit_h_4b8939.pth"
    use_sam_hq: bool = False
    sam_hq_checkpoint: Optional[str] = None
    third_party_root: Optional[str] = None
    box_threshold: float = 0.45
    text_threshold: float = 0.40
    # 有效视野 ROI [x1, y1, x2, y2]，用于过滤鱼眼四周畸变与机身遮挡；None 表示不裁剪
    roi: Optional[Tuple[int, int, int, int]] = (40, 200, 760, 690)
    device: str = "auto"


@dataclass
class DataConfig:
    """输入多模态数据与建图产物路径配置。"""

    pointcloud_path: str = "./data/map/global_map.pcd"
    pose_dir: str = "./data/export/_tf"
    left_image_dir: str = "./data/export/_tower_camera_left_jpeg"
    right_image_dir: Optional[str] = "./data/export/_tower_camera_right_jpeg"
    calibration_path: str = "./data/info/calibration.json"
    output_mask_dir: str = "./outputs/masks"
    output_result_dir: str = "./outputs/semantic_map"
    clean_output_dirs: bool = True


@dataclass
class QuaternionTransformConfig:
    """四元数 + 平移表示的刚体变换配置。"""

    quaternion_xyzw: List[float] = field(
        default_factory=lambda: [-0.0066858, 0.178615, 0.0, 0.983896]
    )
    translation_xyz: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    invert: bool = True


@dataclass
class MatrixTransformConfig:
    """3x3 旋转矩阵 + 3 维平移向量表示的刚体变换配置。"""

    rotation: List[List[float]] = field(
        default_factory=lambda: [
            [0.837668, -0.456608, 0.299701],
            [0.336801, -0.000141, -0.941576],
            [0.429974, 0.889668, 0.153668],
        ]
    )
    translation: List[float] = field(
        default_factory=lambda: [0.029817, -0.068006, -0.027372]
    )


@dataclass
class CameraConfig:
    """相机成像模型、缩放比例与外参标定链配置。"""

    model_type: str = "fisheye"  # "fisheye" 或 "pinhole"
    use_right_camera: bool = False
    intrinsic_scale: Optional[float] = 0.25
    max_time_diff: Optional[int] = None
    base_to_lidar: QuaternionTransformConfig = field(
        default_factory=QuaternionTransformConfig
    )
    lidar_to_left_cam: MatrixTransformConfig = field(
        default_factory=MatrixTransformConfig
    )
    lidar_to_right_cam: MatrixTransformConfig = field(
        default_factory=lambda: MatrixTransformConfig(
            rotation=[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            translation=[0.0, 0.0, 0.0],
        )
    )


@dataclass
class MappingConfig:
    """关键帧触发、多视角语义融合、去噪与实例提取参数配置。"""

    trans_threshold: float = 0.2
    rot_threshold_deg: float = 5.0
    enable_mask_erosion: bool = False
    erosion_kernel_size: int = 5
    erosion_iterations: int = 1
    component_min_points: int = 200
    floor_z_threshold: float = -0.6
    filter_dbscan_eps: float = 0.3
    filter_dbscan_min_samples: int = 100
    filter_min_cluster_size: int = 200
    instance_dbscan_eps: float = 0.3
    instance_dbscan_min_points: int = 100
    representative_top_k: int = 3
    visualize: bool = True


@dataclass
class SemanticsConfig:
    """语义类别字典及各阶段过滤策略配置。"""

    name_to_value: Dict[str, int] = field(
        default_factory=lambda: dict(DEFAULT_NAME_TO_VALUE)
    )
    prompt_exclude_values: List[int] = field(default_factory=lambda: [0, 1])
    depth_filter_exclude_values: List[int] = field(default_factory=lambda: [0, 1, 2])
    instance_exclude_values: List[int] = field(
        default_factory=lambda: [0, 1, 2, 3, 8, 9]
    )

    @property
    def value_to_name(self) -> Dict[int, str]:
        """返回从离散语义值到类别名的反向映射字典。"""
        return {val: name for name, val in self.name_to_value.items()}

    def build_text_prompt(self) -> str:
        """根据配置构造 GroundingDINO 所需的英文句点分隔提示词。"""
        excluded = set(self.prompt_exclude_values)
        names = [
            name for name, val in self.name_to_value.items() if val not in excluded
        ]
        if not names:
            return ""
        return " . ".join(names) + " . "


@dataclass
class QueryConfig:
    """语义检索（2D 栅格 / LLM 自然语言）配置。"""

    object_info_path: str = "./outputs/semantic_map/objectInfo.json"
    semantic_ply_path: str = "./outputs/semantic_map/semanticply.ply"
    grid_resolution: float = 0.1
    grid_padding: float = 1.0
    llm_base_url: str = "http://localhost:11434/v1/"
    llm_api_key: str = "ollama"
    llm_model: str = "llama3.2-vision"
    vlm_model: str = "llama3.2-vision"


@dataclass
class ProjectConfig:
    """项目顶层总配置对象。"""

    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    camera: CameraConfig = field(default_factory=CameraConfig)
    mapping: MappingConfig = field(default_factory=MappingConfig)
    semantics: SemanticsConfig = field(default_factory=SemanticsConfig)
    query: QueryConfig = field(default_factory=QueryConfig)


def _merge_dataclass(instance: Any, overrides: Dict[str, Any]) -> Any:
    """将嵌套字典递归合并到 dataclass 实例中。"""
    for key, value in overrides.items():
        if not hasattr(instance, key):
            raise KeyError(f"配置文件包含未知字段: '{key}'")
        current = getattr(instance, key)
        if hasattr(current, "__dataclass_fields__") and isinstance(value, dict):
            _merge_dataclass(current, value)
        elif key == "roi" and value is not None:
            # 将 YAML/JSON 中的 list 转为固定 4 元组，便于后续解包校验
            if len(value) != 4:
                raise ValueError(f"ROI 配置必须包含 4 个整数 [x1, y1, x2, y2]，当前为: {value}")
            setattr(instance, key, tuple(int(v) for v in value))
        else:
            setattr(instance, key, value)
    return instance


def load_config(config_path: Optional[str] = None) -> ProjectConfig:
    """从 YAML 或 JSON 文件加载项目配置；若未提供路径则返回默认配置。

    Args:
        config_path: 配置文件路径（支持 .yaml / .yml / .json）。

    Returns:
        解析后的 ProjectConfig 对象。
    """
    cfg = ProjectConfig()
    if config_path is None:
        return cfg

    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")

    suffix = path.suffix.lower()
    raw_text = path.read_text(encoding="utf-8")

    if suffix == ".json":
        raw_dict = json.loads(raw_text)
    elif suffix in {".yaml", ".yml"}:
        try:
            import yaml  # 延迟导入，保证无 PyYAML 时仍可通过 JSON 或默认配置运行
        except ImportError as exc:
            raise ImportError(
                "读取 YAML 配置需要安装 PyYAML，请执行: pip install PyYAML"
            ) from exc
        raw_dict = yaml.safe_load(raw_text) or {}
    else:
        raise ValueError(f"不支持的配置文件格式 '{suffix}'，请使用 .yaml 或 .json")

    if not isinstance(raw_dict, dict):
        raise ValueError(f"配置文件根节点必须为映射对象，当前类型: {type(raw_dict).__name__}")

    return _merge_dataclass(cfg, raw_dict)
