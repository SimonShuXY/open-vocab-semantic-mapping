"""流式在线数据集统一契约、深度反投影、室内虚拟稀疏 LiDAR 仿真与合成压力场景。

设计原则：
1. `FramePacket` 仅包含当前单帧传感器数据，从数据结构上杜绝在线建图偷看全局点云；
2. `SparseLiDARSimulator` 支持将稠密 RGB-D 单帧点云重采样为 16/32/64 线稀疏雷达格式，
   用于在 ScanNet / Replica 上压测路线 B 的稀疏防飞点与抗粘连能力；
3. `SyntheticAdjacentChairsDataset` 内置“地板 + 后墙 + 相距仅 6cm 的两把紧邻椅子 + 书桌 +
   穿越视野的动态行人”12 帧合成压力场景，无需任何外部数据与 GPU 即可验证全链路。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from semantic_map.mapping.camera_model import CameraIntrinsics


@dataclass
class FramePacket:
    """在线单帧建图输入数据包（严格仅含单帧局部观测，不含全局点云）。"""

    frame_id: int
    timestamp: float
    rgb: np.ndarray  # (H, W, 3) uint8 RGB
    local_points: np.ndarray  # (M, 3) float32 传感器坐标系单帧点云
    pose_world_sensor: np.ndarray  # (4, 4) float64 T_{world <- sensor}
    intrinsics: CameraIntrinsics
    extrinsic_sensor_cam: Optional[np.ndarray] = None  # (4, 4) T_{cam <- sensor}，None 表示传感器即相机
    local_colors: Optional[np.ndarray] = None  # (M, 3) uint8 可选点云颜色
    depth: Optional[np.ndarray] = None  # (H, W) float32 可选单帧深度图（米）
    side: str = "left"
    # 以下两项仅在合成压力场景或隔离评测后端时填充，真实推理场景为 None
    debug_instance_mask: Optional[np.ndarray] = None
    debug_semantic_mask: Optional[np.ndarray] = None


@dataclass
class EvaluationGroundTruth:
    """仅供离线评测器使用的场景真值点云与语义/实例标注（在线建图器禁止访问）。"""

    gt_points: np.ndarray  # (N, 3) float32
    gt_semantic_labels: np.ndarray  # (N,) int32
    gt_instance_labels: np.ndarray  # (N,) int32，0 或 <0 表示背景/非实例


def depth_to_local_pointcloud(
    depth_m: np.ndarray,
    K: np.ndarray,
    rgb: Optional[np.ndarray] = None,
    pixel_stride: int = 2,
    min_depth: float = 0.1,
    max_depth: float = 10.0,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """将对齐的单帧深度图按针孔内参反投影为相机坐标系下的局部 3D 点云。

    Args:
        depth_m: (H, W) float32 单位为米的深度图。
        K: (3, 3) 相机内参矩阵。
        rgb: 可选 (H, W, 3) uint8 彩色图像（需与深度图分辨率一致）。
        pixel_stride: 像素采样步长（如 2 表示每 2x2 取 1 个点）。
        min_depth, max_depth: 合法深度区间（米）。

    Returns:
        (points_cam, colors_rgb): 局部点云 (M, 3) 与可选对应颜色 (M, 3)。
    """
    h, w = depth_m.shape[:2]
    stride = max(1, int(pixel_stride))
    ys = np.arange(0, h, stride)
    xs = np.arange(0, w, stride)
    grid_x, grid_y = np.meshgrid(xs, ys)

    z = depth_m[grid_y, grid_x]
    valid = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    if not np.any(valid):
        empty_pts = np.empty((0, 3), dtype=np.float32)
        empty_col = np.empty((0, 3), dtype=np.uint8) if rgb is not None else None
        return empty_pts, empty_col

    u = grid_x[valid].astype(np.float64)
    v = grid_y[valid].astype(np.float64)
    zv = z[valid].astype(np.float64)

    fx, fy = float(K[0, 0]), float(K[1, 1])
    cx, cy = float(K[0, 2]), float(K[1, 2])
    xv = (u - cx) * zv / fx
    yv = (v - cy) * zv / fy
    pts = np.stack([xv, yv, zv], axis=-1).astype(np.float32)

    cols = None
    if rgb is not None and rgb.shape[:2] == (h, w):
        cols = rgb[grid_y[valid], grid_x[valid]].astype(np.uint8)
    return pts, cols


class SparseLiDARSimulator:
    """室内虚拟稀疏 LiDAR 采样器：将稠密单帧 RGB-D 点云模拟为 16/32/64 线激光雷达扫描。

    工作原理：在传感器坐标系下计算每个点的俯仰角（Elevation）与方位角（Azimuth），
    按线束数量与水平角分辨率量化为 `(ring_id, azim_bin)` 网格，每格仅保留最近回波点。
    """

    def __init__(
        self,
        num_beams: int = 32,
        vfov_deg: Tuple[float, float] = (-25.0, 25.0),
        h_res_deg: float = 0.4,
    ) -> None:
        self.num_beams = int(num_beams)
        self.vfov_min, self.vfov_max = float(vfov_deg[0]), float(vfov_deg[1])
        self.h_res_deg = float(h_res_deg)

    def sample(
        self,
        points_cam: np.ndarray,
        colors: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """对相机系点云（Z 朝前，X 朝右，Y 朝下）执行虚拟多线激光稀疏采样。"""
        if points_cam.shape[0] == 0:
            return points_cam, colors

        x = points_cam[:, 0]
        y = points_cam[:, 1]
        z = points_cam[:, 2]
        horiz = np.hypot(x, z)
        ranges = np.linalg.norm(points_cam, axis=1)

        # 相机系中 -Y 朝上，因此俯仰角 elev = atan2(-y, sqrt(x^2 + z^2))
        elev_deg = np.degrees(np.arctan2(-y, np.maximum(horiz, 1e-6)))
        azim_deg = np.degrees(np.arctan2(x, np.maximum(z, 1e-6)))

        in_fov = (elev_deg >= self.vfov_min) & (elev_deg <= self.vfov_max)
        if not np.any(in_fov):
            return points_cam[:0], (colors[:0] if colors is not None else None)

        idxs = np.where(in_fov)[0]
        elev_f = elev_deg[idxs]
        azim_f = azim_deg[idxs]
        range_f = ranges[idxs]

        # 量化至 (beam_ring, azimuth_bin)，同槽位仅保留最近点
        ring = np.floor(
            (elev_f - self.vfov_min)
            / max(self.vfov_max - self.vfov_min, 1e-6)
            * self.num_beams
        ).astype(np.int64)
        ring = np.clip(ring, 0, self.num_beams - 1)
        azim_bin = np.floor((azim_f + 180.0) / self.h_res_deg).astype(np.int64)

        key = ring * 100000 + azim_bin
        order = np.argsort(range_f)
        _, first_pos = np.unique(key[order], return_index=True)
        keep = idxs[order[first_pos]]

        return points_cam[keep], (colors[keep] if colors is not None else None)


class OnlineDatasetAdapter(ABC):
    """公开数据集在线流式读取抽象基类。"""

    @abstractmethod
    def __len__(self) -> int:
        """返回序列总帧数。"""

    @abstractmethod
    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        """按时间顺序逐帧产出 `FramePacket`（绝不暴露全局点云）。"""

    def load_eval_ground_truth(
        self,
        target_name_to_value: Optional[Dict[str, int]] = None,
        background_labels: Sequence[int] = (0, 1, 2),
    ) -> Optional[EvaluationGroundTruth]:
        """仅在离线定量评测阶段调用，返回场景全局真值点云与标注。"""
        return None


def _sample_box_surface(
    min_xyz: Tuple[float, float, float],
    max_xyz: Tuple[float, float, float],
    step: float = 0.03,
) -> np.ndarray:
    """在 3D 轴对齐长方体 6 个表面上均匀采样稠密点，用于合成场景渲染与真值构造。"""
    x0, y0, z0 = min_xyz
    x1, y1, z1 = max_xyz
    xs = np.arange(x0, x1 + 1e-6, step)
    ys = np.arange(y0, y1 + 1e-6, step)
    zs = np.arange(z0, z1 + 1e-6, step)

    faces: List[np.ndarray] = []
    # X 方向前后两面
    gy, gz = np.meshgrid(ys, zs, indexing="ij")
    for xv in (x0, x1):
        faces.append(np.column_stack([np.full(gy.size, xv), gy.ravel(), gz.ravel()]))
    # Y 方向左右两面
    gx, gz = np.meshgrid(xs, zs, indexing="ij")
    for yv in (y0, y1):
        faces.append(np.column_stack([gx.ravel(), np.full(gx.size, yv), gz.ravel()]))
    # Z 方向顶底两面
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    for zv in (z0, z1):
        faces.append(np.column_stack([gx.ravel(), gy.ravel(), np.full(gx.size, zv)]))
    return np.vstack(faces).astype(np.float32)


def _look_at_pose(
    cam_pos: np.ndarray, target_pos: np.ndarray, world_up: np.ndarray = np.array([0.0, 0.0, 1.0])
) -> np.ndarray:
    """构造 OpenCV 相机坐标系（+Z 朝前，+X 朝右，+Y 朝下）到世界系的 4x4 位姿矩阵。"""
    z_axis = target_pos - cam_pos
    z_axis = z_axis / np.linalg.norm(z_axis)
    x_axis = np.cross(z_axis, world_up)
    x_axis = x_axis / np.linalg.norm(x_axis)
    y_axis = np.cross(z_axis, x_axis)
    y_axis = y_axis / np.linalg.norm(y_axis)

    pose = np.eye(4, dtype=np.float64)
    pose[:3, 0] = x_axis
    pose[:3, 1] = y_axis
    pose[:3, 2] = z_axis
    pose[:3, 3] = cam_pos
    return pose


class SyntheticAdjacentChairsDataset(OnlineDatasetAdapter):
    """内置零下载合成多帧压力测试集（专用于路线 B 本地端到端回归与防粘连验收）。

    场景布局（世界坐标系，+Z 朝上）：
    - 地面（semantic=1, inst=0）：z = 0.0 水平面；
    - 后方墙壁（semantic=2, inst=0）：x = 3.2 竖直面（验证前景边缘 MAD 飞点过滤）；
    - 椅子 A（semantic=4, inst=1）：x=[1.45, 1.90], y=[0.00, 0.45], z=[0.02, 0.85]；
    - 椅子 B（semantic=4, inst=2）：x=[1.45, 1.90], y=[0.51, 0.96], z=[0.02, 0.85]
      —— 与椅子 A 物理间距仅 6cm！用于严格检验 `cannot_link` 与双层对象池防粘连能力；
    - 书桌（semantic=3, inst=3）：x=[2.05, 2.70], y=[-0.85, -0.15], z=[0.02, 0.76]；
    - 动态行人（semantic=9, inst=4）：仅在第 0–2 帧穿过前方 x=0.95 区域，第 3–11 帧离场，
      用于验证 3D DDA Raycasting 自由空间雕刻能否自动清除动态残影。
    """

    def __init__(
        self,
        num_frames: int = 12,
        img_size: Tuple[int, int] = (160, 200),
        sparse_simulator: Optional[SparseLiDARSimulator] = None,
    ) -> None:
        self.num_frames = int(num_frames)
        self.height, self.width = img_size
        self.sparse_simulator = sparse_simulator

        self.K = np.array(
            [
                [180.0, 0.0, self.width * 0.5],
                [0.0, 180.0, self.height * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        self.intrinsics = CameraIntrinsics(
            K=self.K,
            D=np.zeros(4, dtype=np.float64),
            orig_width=self.width,
            orig_height=self.height,
        )

        # 预构建静态几何场景点（仅用于逐帧 Z-Buffer 合成渲染与离线评测真值）
        self._static_pts, self._static_cols, self._static_sem, self._static_inst = (
            self._build_static_scene()
        )
        self._poses = self._build_camera_trajectory()

    @staticmethod
    def _build_static_scene() -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pts_list: List[np.ndarray] = []
        col_list: List[np.ndarray] = []
        sem_list: List[np.ndarray] = []
        inst_list: List[np.ndarray] = []

        def _add(pts: np.ndarray, rgb: Tuple[int, int, int], sem: int, inst: int) -> None:
            n = pts.shape[0]
            pts_list.append(pts)
            col_list.append(np.tile(np.array(rgb, dtype=np.uint8), (n, 1)))
            sem_list.append(np.full(n, sem, dtype=np.int32))
            inst_list.append(np.full(n, inst, dtype=np.int32))

        # 1) 地面 (z=0.0)
        gx, gy = np.meshgrid(np.arange(-0.5, 3.3, 0.04), np.arange(-1.4, 1.8, 0.04))
        floor_pts = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)]).astype(np.float32)
        _add(floor_pts, (185, 185, 185), sem=1, inst=0)

        # 2) 后墙 (x=3.2)
        wy, wz = np.meshgrid(np.arange(-1.4, 1.8, 0.04), np.arange(0.04, 2.0, 0.04))
        wall_pts = np.column_stack([np.full(wy.size, 3.2), wy.ravel(), wz.ravel()]).astype(np.float32)
        _add(wall_pts, (220, 220, 210), sem=2, inst=0)

        # 3) 椅子 A (semantic=4, inst=1) — 蓝色
        chair_a = _sample_box_surface((1.45, 0.00, 0.02), (1.90, 0.45, 0.85), step=0.025)
        _add(chair_a, (45, 110, 220), sem=4, inst=1)

        # 4) 椅子 B (semantic=4, inst=2) — 仅距椅子 A 6cm，橙色
        chair_b = _sample_box_surface((1.45, 0.51, 0.02), (1.90, 0.96, 0.85), step=0.025)
        _add(chair_b, (230, 120, 40), sem=4, inst=2)

        # 5) 书桌 (semantic=3, inst=3) — 棕色
        desk = _sample_box_surface((2.05, -0.85, 0.02), (2.70, -0.15, 0.76), step=0.03)
        _add(desk, (150, 95, 50), sem=3, inst=3)

        return (
            np.vstack(pts_list),
            np.vstack(col_list),
            np.concatenate(sem_list),
            np.concatenate(inst_list),
        )

    def _build_camera_trajectory(self) -> List[np.ndarray]:
        poses: List[np.ndarray] = []
        target = np.array([1.75, 0.25, 0.45], dtype=np.float64)
        for i in range(self.num_frames):
            t = i / max(1, self.num_frames - 1)
            cam_pos = np.array(
                [
                    -0.35 + 0.35 * np.sin(t * np.pi),
                    -0.70 + 1.90 * t,
                    1.15 + 0.05 * np.cos(t * np.pi),
                ],
                dtype=np.float64,
            )
            poses.append(_look_at_pose(cam_pos, target))
        return poses

    def _render_frame(self, frame_idx: int) -> FramePacket:
        pose = self._poses[frame_idx]
        T_cam_world = np.linalg.inv(pose)

        pts = self._static_pts
        cols = self._static_cols
        sems = self._static_sem
        insts = self._static_inst

        # 前 3 帧加入一个行走中的动态行人（随后离场，用于验证 Raycasting 自动清理）
        if frame_idx < 3:
            py = -0.25 + 0.35 * frame_idx
            person_pts = _sample_box_surface((0.85, py, 0.04), (1.12, py + 0.28, 1.35), step=0.025)
            n_p = person_pts.shape[0]
            pts = np.vstack([pts, person_pts])
            cols = np.vstack([cols, np.tile(np.array((210, 45, 75), dtype=np.uint8), (n_p, 1))])
            sems = np.concatenate([sems, np.full(n_p, 9, dtype=np.int32)])
            insts = np.concatenate([insts, np.full(n_p, 4, dtype=np.int32)])

        # 变换至相机系并做 2x2 Splatting Z-Buffer 渲染，确保表面封闭无穿孔
        pts_cam = pts @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
        front = pts_cam[:, 2] > 0.2
        pts_f = pts_cam[front]
        cols_f = cols[front]
        sems_f = sems[front]
        insts_f = insts[front]

        proj = (self.K @ pts_f.T).T
        u = np.round(proj[:, 0] / proj[:, 2]).astype(int)
        v = np.round(proj[:, 1] / proj[:, 2]).astype(int)
        z = pts_f[:, 2]

        h, w = self.height, self.width
        depth = np.full((h, w), np.inf, dtype=np.float32)
        rgb = np.zeros((h, w, 3), dtype=np.uint8)
        sem_mask = np.zeros((h, w), dtype=np.int32)
        inst_mask = np.zeros((h, w), dtype=np.int32)

        # 按深度降序覆盖（远点先画，近点覆盖远点），并进行 3x3 邻域填孔
        order = np.argsort(-z)
        u_s, v_s, z_s = u[order], v[order], z[order]
        cols_s, sems_s, insts_s = cols_f[order], sems_f[order], insts_f[order]

        for du in (-1, 0, 1):
            for dv in (-1, 0, 1):
                uu = u_s + du
                vv = v_s + dv
                valid = (uu >= 0) & (uu < w) & (vv >= 0) & (vv < h)
                uu_v, vv_v = uu[valid], vv[valid]
                depth[vv_v, uu_v] = z_s[valid]
                rgb[vv_v, uu_v] = cols_s[valid]
                sem_mask[vv_v, uu_v] = sems_s[valid]
                inst_mask[vv_v, uu_v] = insts_s[valid]

        depth[~np.isfinite(depth)] = 0.0
        local_pts, local_cols = depth_to_local_pointcloud(
            depth, self.K, rgb=rgb, pixel_stride=1, min_depth=0.2, max_depth=8.0
        )
        if self.sparse_simulator is not None:
            local_pts, local_cols = self.sparse_simulator.sample(local_pts, local_cols)

        return FramePacket(
            frame_id=frame_idx,
            timestamp=float(frame_idx) * 0.5,
            rgb=rgb,
            local_points=local_pts,
            local_colors=local_cols,
            depth=depth,
            pose_world_sensor=pose,
            intrinsics=self.intrinsics,
            extrinsic_sensor_cam=None,
            side="left",
            debug_instance_mask=inst_mask,
            debug_semantic_mask=sem_mask,
        )

    def __len__(self) -> int:
        return self.num_frames

    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        yielded = 0
        for idx in range(0, self.num_frames, max(1, frame_stride)):
            if max_frames is not None and yielded >= max_frames:
                break
            yield self._render_frame(idx)
            yielded += 1

    def load_eval_ground_truth(
        self,
        target_name_to_value: Optional[Dict[str, int]] = None,
        background_labels: Sequence[int] = (0, 1, 2),
    ) -> EvaluationGroundTruth:
        """返回静态场景真值（不含已离开的动态行人，用于检验动态残影是否被彻底清除）。"""
        return EvaluationGroundTruth(
            gt_points=self._static_pts.copy(),
            gt_semantic_labels=self._static_sem.copy(),
            gt_instance_labels=self._static_inst.copy(),
        )
