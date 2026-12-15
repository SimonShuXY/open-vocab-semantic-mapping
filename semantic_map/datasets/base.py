"""统一公开数据集数据契约（FramePacket / GlobalScenePacket）与通用几何工具。"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, Iterator, List, Optional, Tuple

import numpy as np

from semantic_map.mapping.camera_model import CameraIntrinsics


@dataclass
class FramePacket:
    """单帧多模态观测标准数据包。"""

    frame_id: int
    timestamp: float
    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    pose_world_sensor: np.ndarray  # (4, 4) T_{world <- sensor}
    intrinsics: CameraIntrinsics
    local_points: Optional[np.ndarray] = None  # (M, 3) 传感器系单帧点云
    local_colors: Optional[np.ndarray] = None  # (M, 3) 浮点 [0, 1] 或 uint8
    depth_map: Optional[np.ndarray] = None  # (H, W) float32 深度图（米）
    extrinsic_sensor_cam: Optional[np.ndarray] = None  # (4, 4) T_{cam <- sensor}
    side: str = "left"
    metadata: Dict[str, object] = field(default_factory=dict)

    def get_world_to_cam(self) -> np.ndarray:
        """计算当前帧世界系到相机光心系的变换矩阵 T_{cam <- world}。"""
        T_sensor_world = np.linalg.inv(self.pose_world_sensor)
        if self.extrinsic_sensor_cam is not None:
            return self.extrinsic_sensor_cam @ T_sensor_world
        return T_sensor_world

    def get_cam_position_world(self) -> np.ndarray:
        """返回当前帧相机光心在世界坐标系下的三维位置 (3,)。"""
        T_world_cam = np.linalg.inv(self.get_world_to_cam())
        return T_world_cam[:3, 3]


@dataclass
class GlobalScenePacket:
    """离线全局场景点云及可选评测真值数据包（路线 A 与评测器专用）。"""

    scene_id: str
    global_points: np.ndarray  # (N, 3) float64/float32 全局点云
    global_colors: Optional[np.ndarray] = None  # (N, 3) float32 范围 [0, 1]
    global_normals: Optional[np.ndarray] = None  # (N, 3) float32 单位法向量
    gt_semantic_labels: Optional[np.ndarray] = None  # (N,) int32 语义真值
    gt_instance_labels: Optional[np.ndarray] = None  # (N,) int32 实例真值
    gt_room_labels: Optional[np.ndarray] = None  # (N,) int32 房间归属真值
    label_id_to_name: Dict[int, str] = field(default_factory=dict)
    gt_relations: List[Dict[str, object]] = field(default_factory=list)


@dataclass
class ReferQuerySample:
    """复杂空间指代/多模态检索评测样本（兼容 ScanRefer / Nr3D / Sr3D / Multi3DRefer）。"""

    query_id: str
    scene_id: str
    text: str
    gt_object_id: int
    gt_bbox_min: Optional[List[float]] = None
    gt_bbox_max: Optional[List[float]] = None
    target_class: Optional[str] = None
    # Multi3DRefer 支持单条查询匹配多个目标实例（0/1/多目标）
    gt_object_ids: List[int] = field(default_factory=list)
    gt_bboxes: List[Tuple[List[float], List[float]]] = field(default_factory=list)


def depth_to_local_points(
    depth_m: np.ndarray,
    K: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    stride: int = 2,
    min_depth: float = 0.2,
    max_depth: float = 8.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """将单帧针孔深度图（单位：米）反投影为相机坐标系下的局部 3D 点云。"""
    h, w = depth_m.shape[:2]
    vs = np.arange(0, h, stride, dtype=np.float64)
    us = np.arange(0, w, stride, dtype=np.float64)
    grid_u, grid_v = np.meshgrid(us, vs)

    z = depth_m[::stride, ::stride].astype(np.float64)
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)

    u_v = grid_u[valid]
    v_v = grid_v[valid]
    z_v = z[valid]

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    x_v = (u_v - cx) * z_v / fx
    y_v = (v_v - cy) * z_v / fy
    points = np.stack([x_v, y_v, z_v], axis=-1)

    colors = None
    if rgb is not None:
        rgb_sub = rgb[::stride, ::stride]
        colors = rgb_sub[valid].astype(np.float32) / 255.0

    return points, colors


class SparseLiDARSimulator:
    """室内虚拟稀疏激光雷达重采样器（按垂直线束与水平角分辨率降采样）。"""

    def __init__(
        self,
        num_rings: int = 32,
        fov_v_deg: Tuple[float, float] = (-20.0, 20.0),
        horiz_res_deg: float = 0.4,
    ) -> None:
        self.num_rings = num_rings
        self.fov_v_min = np.radians(fov_v_deg[0])
        self.fov_v_max = np.radians(fov_v_deg[1])
        self.horiz_res = np.radians(horiz_res_deg)

    def sample(
        self, points_cam: np.ndarray, colors: Optional[np.ndarray] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """对相机系点云执行虚拟激光雷达线束稀疏采样。"""
        if points_cam.shape[0] == 0:
            return points_cam, colors

        r = np.linalg.norm(points_cam, axis=1)
        valid_r = r > 1e-3
        pts = points_cam[valid_r]
        r = r[valid_r]
        cols = colors[valid_r] if colors is not None else None

        elev = np.arcsin(np.clip(-pts[:, 1] / r, -1.0, 1.0))
        azim = np.arctan2(pts[:, 0], pts[:, 2])

        in_fov = (elev >= self.fov_v_min) & (elev <= self.fov_v_max)
        if not np.any(in_fov):
            return np.empty((0, 3), dtype=np.float64), (
                np.empty((0, 3), dtype=np.float32) if cols is not None else None
            )

        pts, r, elev, azim = pts[in_fov], r[in_fov], elev[in_fov], azim[in_fov]
        if cols is not None:
            cols = cols[in_fov]

        ring_idx = np.floor(
            (elev - self.fov_v_min)
            / max(self.fov_v_max - self.fov_v_min, 1e-6)
            * self.num_rings
        ).astype(int)
        ring_idx = np.clip(ring_idx, 0, self.num_rings - 1)
        azim_idx = np.floor((azim + np.pi) / self.horiz_res).astype(int)

        order = np.argsort(r)
        keys = ring_idx[order] * 100000 + azim_idx[order]
        _, first_unique = np.unique(keys, return_index=True)
        keep = order[first_unique]
        return pts[keep], (cols[keep] if cols is not None else None)


class BaseDatasetAdapter(ABC):
    """公开数据集适配器统一抽象基类。"""

    def __init__(self, scene_id: str) -> None:
        self.scene_id = scene_id

    @abstractmethod
    def load_global_scene(self) -> GlobalScenePacket:
        """加载全局点云与可选语义/实例/房间评测真值。"""

    @abstractmethod
    def iter_frames(self) -> Iterator[FramePacket]:
        """按时序逐帧产出 `FramePacket`。"""

    def load_refer_queries(self) -> List[ReferQuerySample]:
        """可选：加载该场景对应的自然语言/空间指代检索评测集。"""
        return []
