"""Stage B2：单帧局部点云前置几何净化模块。

严格仅操作当前单帧局部点云（零全局点云依赖），按四步完成几何净化：
1. 有效测距范围裁剪 `[min_range, max_range]`，去除近距盲区畸变与远距大误差点；
2. 单帧前置地面剥离（世界系重力法向量约束 RANSAC），从物理上切断相邻物体通过地面桥接粘连；
3. 对每个独立 2D 实例掩码向内腐蚀，结合 **深度中位数 + MAD 主峰过滤** 剔除边缘背景飞点拖尾；
4. 基于局部体素 26-邻域连通分量仅保留最大主簇，输出干净的单帧 3D 实例观测 `SingleFrameObservation`。
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from semantic_map.datasets.base import FramePacket
from semantic_map.online.config import FrameCleanerConfig
from semantic_map.perception.online_segmenter import InstanceMask2D


@dataclass
class SingleFrameObservation:
    """经过单帧几何净化后的单个前景物体 3D 观测数据包。"""

    obs_2d_idx: int
    frame_id: int
    side: str
    class_id: int
    class_name: str
    confidence: float
    points_world: np.ndarray  # (K, 3) float32 净化后的世界系前景点云
    colors: Optional[np.ndarray]  # (K, 3) uint8 可选颜色
    median_depth: float  # 相机系中位数观测距离（米）
    is_border_truncated: bool
    feature: Optional[np.ndarray]
    mask_2d: np.ndarray  # (H, W) bool 原始 2D 实例掩码（供同帧共视排斥判定）
    bbox_xyxy: Tuple[float, float, float, float]


@dataclass
class CleanedFrameBundle:
    """单帧几何净化输出集合（分流地面、未认领背景结构、射线终点与前景观测实例）。"""

    sensor_origin_world: np.ndarray  # (3,) float64 当前帧传感器光心世界坐标
    ground_points_world: np.ndarray  # (G, 3) float32 当前帧地面点云
    background_points_world: np.ndarray  # (B, 3) float32 非地面且非前景的结构背景点（墙面等）
    ray_endpoints_world: np.ndarray  # (R, 3) float32 全帧有效测量点（用于 3D DDA Raycasting）
    observations: List[SingleFrameObservation]


def segment_ground_single_frame_ransac(
    points_world: np.ndarray,
    dist_thresh: float = 0.04,
    num_iters: int = 150,
    normal_cos_thresh: float = 0.90,
    z_percentile: float = 25.0,
    seed: int = 42,
) -> np.ndarray:
    """对单帧世界系点云执行重力法向量约束的快速 RANSAC 地面剥离。

    在世界坐标系下进行拟合（`pose_world_sensor` 已将重力方向对齐至 +Z 轴），
    因此无论相机俯仰角如何变化，地面法线始终接近 `(0, 0, ±1)`。

    Args:
        points_world: (M, 3) 当前单帧点云的世界坐标。
        dist_thresh: 平面内点垂直距离阈值（米）。
        num_iters: RANSAC 随机采样迭代次数。
        normal_cos_thresh: 平面法向量与 Z 轴夹角余弦下限（如 0.90 ≈ cos 25°）。
        z_percentile: 优先从最低高度百分位带抽取地面候选点，防止把高处桌面拟合为地面。
        seed: 固定随机种子确保实验可复现。

    Returns:
        ground_mask: (M,) bool 掩码，True 表示属于当前帧地面点。
    """
    n_pts = points_world.shape[0]
    if n_pts < 30:
        return np.zeros(n_pts, dtype=bool)

    z_vals = points_world[:, 2]
    z_cut = float(np.percentile(z_vals, z_percentile))
    z_min = float(z_vals.min())
    cand_mask = z_vals <= max(z_cut, z_min + 0.15)
    cand_pts = points_world[cand_mask]
    if cand_pts.shape[0] < 20:
        return np.zeros(n_pts, dtype=bool)

    rng = np.random.default_rng(seed)
    n_cand = cand_pts.shape[0]
    best_inliers = 0
    best_plane: Optional[Tuple[np.ndarray, float]] = None

    for _ in range(num_iters):
        idx = rng.choice(n_cand, size=3, replace=False)
        p0, p1, p2 = cand_pts[idx[0]], cand_pts[idx[1]], cand_pts[idx[2]]
        normal = np.cross(p1 - p0, p2 - p0)
        norm_len = float(np.linalg.norm(normal))
        if norm_len < 1e-6:
            continue
        normal = normal / norm_len
        # 法向量必须接近竖直方向，排除墙面和竖直家具平面
        if abs(float(normal[2])) < normal_cos_thresh:
            continue
        if normal[2] < 0:
            normal = -normal

        d = -float(np.dot(normal, p0))
        dists = np.abs(cand_pts @ normal + d)
        inlier_cnt = int(np.count_nonzero(dists <= dist_thresh))
        if inlier_cnt > best_inliers:
            best_inliers = inlier_cnt
            best_plane = (normal, d)

    if best_plane is None or best_inliers < max(15, int(0.15 * n_cand)):
        return np.zeros(n_pts, dtype=bool)

    normal, d = best_plane
    # 使用 SVD 在内点上最小二乘精化平面方程
    inlier_cand = cand_pts[np.abs(cand_pts @ normal + d) <= dist_thresh]
    centroid = inlier_cand.mean(axis=0)
    _, _, vh = np.linalg.svd(inlier_cand - centroid, full_matrices=False)
    refined_n = vh[-1]
    if refined_n[2] < 0:
        refined_n = -refined_n
    if abs(float(refined_n[2])) >= normal_cos_thresh:
        normal = refined_n
        d = -float(np.dot(normal, centroid))

    all_dists = np.abs(points_world @ normal + d)
    return all_dists <= dist_thresh


def keep_largest_voxel_component(
    points: np.ndarray, voxel_size: float = 0.06
) -> np.ndarray:
    """基于 26-邻域体素连通分量提取，返回属于最大空间连通主簇的点索引布尔掩码。

    相比逐点欧氏距离聚类，体素图 BFS 复杂度为 $O(M)$ 且无需 Open3D 依赖，
    单帧仅需不足 1ms 即可剔除前景物体外围飘散的孤立噪声点群。
    """
    n_pts = points.shape[0]
    if n_pts == 0:
        return np.zeros(0, dtype=bool)

    vcoords = np.floor(points / voxel_size).astype(np.int32)
    voxel_to_pts: Dict[Tuple[int, int, int], List[int]] = {}
    for i, vc in enumerate(vcoords):
        key = (int(vc[0]), int(vc[1]), int(vc[2]))
        voxel_to_pts.setdefault(key, []).append(i)

    visited = set()
    best_indices: List[int] = []
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]

    for start_key in voxel_to_pts:
        if start_key in visited:
            continue
        queue = deque([start_key])
        visited.add(start_key)
        comp_pts: List[int] = []

        while queue:
            cur = queue.popleft()
            comp_pts.extend(voxel_to_pts[cur])
            cx, cy, cz = cur
            for dx, dy, dz in offsets:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in voxel_to_pts and nb not in visited:
                    visited.add(nb)
                    queue.append(nb)

        if len(comp_pts) > len(best_indices):
            best_indices = comp_pts

    keep_mask = np.zeros(n_pts, dtype=bool)
    keep_mask[best_indices] = True
    return keep_mask


class FrameCleaner:
    """路线 B 单帧局部点云几何净化引擎（Stage B2）。"""

    def __init__(self, cfg: FrameCleanerConfig) -> None:
        self.cfg = cfg

    @staticmethod
    def _project_cam_points(
        pts_cam: np.ndarray, frame: FramePacket
    ) -> Tuple[np.ndarray, np.ndarray]:
        """将相机坐标系点云投影为像素坐标，兼容标准针孔与鱼眼畸变参数。"""
        h, w = frame.rgb.shape[:2]
        K = frame.intrinsics.get_scaled_K(img_size=(h, w), explicit_scale=None)
        D = frame.intrinsics.D

        if np.any(np.abs(D) > 1e-8):
            pts_r = np.ascontiguousarray(pts_cam, dtype=np.float64).reshape(-1, 1, 3)
            uv_f, _ = cv2.fisheye.projectPoints(
                pts_r, np.zeros((3, 1)), np.zeros((3, 1)), K, D
            )
            uv = np.round(uv_f.reshape(-1, 2)).astype(int)
        else:
            proj = (K @ pts_cam.T).T
            z_safe = np.maximum(proj[:, 2:3], 1e-6)
            uv = np.round(proj[:, :2] / z_safe).astype(int)

        in_bounds = (
            (pts_cam[:, 2] > 0.05)
            & (uv[:, 0] >= 0)
            & (uv[:, 0] < w)
            & (uv[:, 1] >= 0)
            & (uv[:, 1] < h)
        )
        return uv, in_bounds

    def clean_frame(
        self, frame: FramePacket, masks_2d: List[InstanceMask2D]
    ) -> CleanedFrameBundle:
        """执行完整的单帧几何净化与 3D 实例观测生成。"""
        pose_ws = frame.pose_world_sensor
        sensor_origin = pose_ws[:3, 3].astype(np.float64).copy()

        local_pts = frame.local_points
        local_cols = frame.local_colors
        if local_pts.shape[0] == 0:
            empty = np.empty((0, 3), dtype=np.float32)
            return CleanedFrameBundle(sensor_origin, empty, empty, empty, [])

        # 1) 有效测距范围裁剪（传感器坐标系欧氏距离）
        ranges = np.linalg.norm(local_pts, axis=1)
        valid_range = (ranges >= self.cfg.min_range) & (ranges <= self.cfg.max_range)
        local_pts = local_pts[valid_range]
        if local_cols is not None:
            local_cols = local_cols[valid_range]

        if local_pts.shape[0] == 0:
            empty = np.empty((0, 3), dtype=np.float32)
            return CleanedFrameBundle(sensor_origin, empty, empty, empty, [])

        # 变换到世界坐标系与相机坐标系
        pts_world = (local_pts @ pose_ws[:3, :3].T + pose_ws[:3, 3]).astype(np.float32)
        if frame.extrinsic_sensor_cam is not None:
            T_cs = frame.extrinsic_sensor_cam
            pts_cam = (local_pts @ T_cs[:3, :3].T + T_cs[:3, 3]).astype(np.float32)
        else:
            pts_cam = local_pts.astype(np.float32)

        # 2) 前置单帧地面剥离（在投影前景掩码前切离地面，物理阻断家具底部粘连）
        if self.cfg.enable_ground_removal:
            ground_mask = segment_ground_single_frame_ransac(
                pts_world,
                dist_thresh=self.cfg.ground_ransac_dist,
                num_iters=self.cfg.ground_ransac_iters,
                normal_cos_thresh=self.cfg.ground_normal_cos_thresh,
                z_percentile=self.cfg.ground_z_percentile,
            )
        else:
            ground_mask = np.zeros(pts_world.shape[0], dtype=bool)

        ground_world = pts_world[ground_mask]
        non_ground_idxs = np.where(~ground_mask)[0]
        if non_ground_idxs.size == 0:
            return CleanedFrameBundle(
                sensor_origin_world=sensor_origin,
                ground_points_world=ground_world,
                background_points_world=np.empty((0, 3), dtype=np.float32),
                ray_endpoints_world=pts_world,
                observations=[],
            )

        ng_pts_world = pts_world[non_ground_idxs]
        ng_pts_cam = pts_cam[non_ground_idxs]
        ng_cols = local_cols[non_ground_idxs] if local_cols is not None else None

        # 3) 将非地面单帧点投影到当前相机平面，逐 2D 实例掩码执行腐蚀 + MAD 主峰滤波 + 主簇保留
        uv, in_bounds = self._project_cam_points(ng_pts_cam, frame)
        # 凡是落入任意原始前景 2D 掩码内的点均不写入静态墙面背景（避免腐蚀边与动态目标边形成假墙面光环）
        in_any_raw_fg_mask = np.zeros(ng_pts_world.shape[0], dtype=bool)
        observations: List[SingleFrameObservation] = []

        h, w = frame.rgb.shape[:2]
        # 按图像分辨率做安全上限约束：避免在低分辨率调试图上过度腐蚀吞没细长物体
        raw_erode_px = max(0, int(self.cfg.mask_erosion_px))
        erode_px = (
            min(raw_erode_px, max(1, min(h, w) // 80)) if raw_erode_px > 0 else 0
        )
        erode_kernel = (
            np.ones((2 * erode_px + 1, 2 * erode_px + 1), dtype=np.uint8)
            if erode_px > 0
            else None
        )

        valid_proj_idxs = np.where(in_bounds)[0]
        uv_valid = uv[valid_proj_idxs]

        for obs_2d_idx, inst2d in enumerate(masks_2d):
            raw_m = inst2d.mask
            raw_hits = raw_m[uv_valid[:, 1], uv_valid[:, 0]]
            in_any_raw_fg_mask[valid_proj_idxs[raw_hits]] = True

            if erode_kernel is not None:
                eroded_m = (
                    cv2.erode(raw_m.astype(np.uint8), erode_kernel, iterations=1) > 0
                )
                # 极小/远距物体若腐蚀过度则回退至原始掩码，防止误丢小目标
                use_mask = eroded_m if int(eroded_m.sum()) >= 16 else raw_m
            else:
                use_mask = raw_m

            hits = use_mask[uv_valid[:, 1], uv_valid[:, 0]]
            if int(hits.sum()) < self.cfg.min_obs_points:
                continue

            cand_ng_idxs = valid_proj_idxs[hits]
            cand_depths = ng_pts_cam[cand_ng_idxs, 2]

            # MAD（中位数绝对偏差）深度主峰过滤：保留大型家具完整纵深，同时稳健剔除远景墙壁飞点
            d_med = float(np.median(cand_depths))
            mad = float(np.median(np.abs(cand_depths - d_med)))
            tol = max(self.cfg.depth_mad_scale * mad, self.cfg.depth_min_tol)
            core_depth_mask = np.abs(cand_depths - d_med) <= tol
            cand_ng_idxs = cand_ng_idxs[core_depth_mask]

            if cand_ng_idxs.size < self.cfg.min_obs_points:
                continue

            # 局部体素连通分量过滤：仅保留最大主连通簇，彻底切掉孤立尾巴点
            cand_world = ng_pts_world[cand_ng_idxs]
            main_comp_mask = keep_largest_voxel_component(
                cand_world, voxel_size=self.cfg.cluster_voxel_size
            )
            final_ng_idxs = cand_ng_idxs[main_comp_mask]
            if final_ng_idxs.size < self.cfg.min_obs_points:
                continue

            final_world = ng_pts_world[final_ng_idxs]
            final_cols = ng_cols[final_ng_idxs] if ng_cols is not None else None
            final_med_depth = float(np.median(ng_pts_cam[final_ng_idxs, 2]))

            observations.append(
                SingleFrameObservation(
                    obs_2d_idx=obs_2d_idx,
                    frame_id=frame.frame_id,
                    side=frame.side,
                    class_id=inst2d.class_id,
                    class_name=inst2d.class_name,
                    confidence=inst2d.confidence,
                    points_world=final_world,
                    colors=final_cols,
                    median_depth=final_med_depth,
                    is_border_truncated=inst2d.is_border_truncated,
                    feature=inst2d.feature,
                    mask_2d=inst2d.mask,
                    bbox_xyxy=inst2d.bbox_xyxy,
                )
            )

        # 仅将位于视野内且不属于任何前景 2D 掩码的非地面点归入静态结构背景（墙面等）
        background_world = ng_pts_world[~in_any_raw_fg_mask]
        return CleanedFrameBundle(
            sensor_origin_world=sensor_origin,
            ground_points_world=ground_world,
            background_points_world=background_world,
            ray_endpoints_world=pts_world,
            observations=observations,
        )
