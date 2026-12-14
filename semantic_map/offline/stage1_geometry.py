"""路线 A Stage A1：全局点云结构平面分解（地面/天花板/墙体）与 3D Superpoints 过分割。

上游输入：`GlobalScenePacket`（来自 ScanNet / Replica / Matterport3D / S3DIS / Synthetic）
下游输出：`GeometryDecompositionResult`（供 Stage A2 可见性投影与超点聚类、Stage A4 房间与墙面关系使用）

核心算法设计：
1. **体素预下采样**（可选）：均匀化全局点云密度，避免近景过密点主导平面拟合；
2. **表面法向量估计**：优先使用已有法线或 Open3D KDTree，无 Open3D 时自动使用
   `scipy.spatial.cKDTree` + 局部 PCA 精确估计法线；
3. **法向量约束 RANSAC 地面与天花板分离**：仅在 $|n_z| > \cos\theta$ 的水平法线候选点中
   拟合主平面，彻底替代 v1 的固定高度硬截断 `z <= -0.6`；
4. **多平面墙体提取**：在 $|n_z| < 0.25$ 的竖直表面候选中迭代运行 RANSAC 提取主墙面集合；
5. **3D Superpoints 过分割**：对剩余前景物体点基于空间邻接、法线夹角与颜色相似度执行
   图连通聚合，生成贴合几何曲面的三维超点原子单元。
"""

from __future__ import annotations

from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree

from semantic_map.datasets.base import GlobalScenePacket
from semantic_map.offline.schema import GeometryDecompositionResult, PlaneModel


def voxel_downsample_arrays(
    points: np.ndarray,
    colors: Optional[np.ndarray],
    normals: Optional[np.ndarray],
    voxel_size: float,
) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    """纯 NumPy 体素网格下采样，对落入同一体素的点取坐标/颜色/法线均值。"""
    if voxel_size is None or voxel_size <= 0 or points.shape[0] == 0:
        return points, colors, normals

    coords = np.floor(points / float(voxel_size)).astype(np.int64)
    _, inv, counts = np.unique(coords, axis=0, return_inverse=True, return_counts=True)
    n_voxels = counts.shape[0]

    pts_out = np.zeros((n_voxels, 3), dtype=np.float64)
    np.add.at(pts_out, inv, points)
    pts_out /= counts[:, None]

    cols_out = None
    if colors is not None:
        cols_out = np.zeros((n_voxels, 3), dtype=np.float32)
        np.add.at(cols_out, inv, colors)
        cols_out /= counts[:, None]

    nrm_out = None
    if normals is not None:
        nrm_out = np.zeros((n_voxels, 3), dtype=np.float32)
        np.add.at(nrm_out, inv, normals)
        norms = np.linalg.norm(nrm_out, axis=1, keepdims=True)
        nrm_out = nrm_out / np.where(norms > 1e-6, norms, 1.0)

    return pts_out, cols_out, nrm_out


def estimate_normals_pca(
    points: np.ndarray, k_neighbors: int = 20
) -> np.ndarray:
    """使用 Open3D（若可用）或 SciPy cKDTree 局部 PCA 估计单位表面法向量。"""
    try:
        import open3d as o3d

        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamKNN(knn=min(k_neighbors, max(3, len(points))))
        )
        return np.asarray(pcd.normals, dtype=np.float32)
    except ImportError:
        pass

    n_pts = points.shape[0]
    k = min(k_neighbors, max(3, n_pts))
    tree = cKDTree(points)
    _, nn_idx = tree.query(points, k=k)
    normals = np.zeros((n_pts, 3), dtype=np.float32)

    for i in range(n_pts):
        nbrs = points[nn_idx[i]]
        centered = nbrs - nbrs.mean(axis=0)
        cov = centered.T @ centered
        eigvals, eigvecs = np.linalg.eigh(cov)
        n = eigvecs[:, 0]  # 最小特征值对应的特征向量即局部法线
        norm = np.linalg.norm(n)
        normals[i] = (n / norm) if norm > 1e-8 else np.array([0.0, 0.0, 1.0])
    return normals


def fit_plane_ransac(
    points: np.ndarray,
    dist_thresh: float = 0.05,
    num_iters: int = 400,
    normal_constraint_fn=None,
    seed: int = 42,
) -> Optional[Tuple[np.ndarray, float, np.ndarray]]:
    """纯 NumPy 法向量约束 RANSAC 平面拟合（方程 `n·x + d = 0`，`||n||=1`）。

    Returns:
        `(normal, d, inlier_mask)`；若未找到合法平面则返回 None。
    """
    n_pts = points.shape[0]
    if n_pts < 3:
        return None

    rng = np.random.default_rng(seed)
    best_count = 0
    best_plane: Optional[Tuple[np.ndarray, float]] = None

    for _ in range(num_iters):
        sample_idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = points[sample_idx]
        normal = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(normal))
        if norm < 1e-6:
            continue
        normal = normal / norm
        if normal_constraint_fn is not None and not normal_constraint_fn(normal):
            continue

        d = -float(np.dot(normal, p0))
        dists = np.abs(points @ normal + d)
        count = int(np.count_nonzero(dists <= dist_thresh))
        if count > best_count:
            best_count = count
            best_plane = (normal, d)

    if best_plane is None or best_count < 3:
        return None

    normal, d = best_plane
    inlier_mask = np.abs(points @ normal + d) <= dist_thresh
    # 对内点做一次 SVD 最小二乘精化平面方程
    inlier_pts = points[inlier_mask]
    centroid = inlier_pts.mean(axis=0)
    _, _, vt = np.linalg.svd(inlier_pts - centroid, full_matrices=False)
    refined_n = vt[-1]
    refined_n = refined_n / max(np.linalg.norm(refined_n), 1e-8)
    if np.dot(refined_n, normal) < 0:
        refined_n = -refined_n
    refined_d = -float(np.dot(refined_n, centroid))
    refined_mask = np.abs(points @ refined_n + refined_d) <= dist_thresh
    return refined_n, refined_d, refined_mask


class GeometryDecomposer:
    """Stage A1 执行器：全局几何平面分解与 3D 超点过分割。"""

    def __init__(self, cfg: Dict[str, object]) -> None:
        self.cfg = cfg

    def _extract_horizontal_plane(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        candidate_indices: np.ndarray,
        role: str,
        plane_id: int,
    ) -> Tuple[np.ndarray, Optional[PlaneModel]]:
        """在给定候选中用垂直法线约束 RANSAC 提取地面或天花板。"""
        cos_thresh = float(self.cfg.get("ground_normal_cos_thresh", 0.92))
        dist_thresh = float(self.cfg.get("ground_dist_thresh", 0.05))
        iters = int(self.cfg.get("ground_ransac_iters", 500))

        mask_out = np.zeros(points.shape[0], dtype=bool)
        if candidate_indices.size < 30:
            return mask_out, None

        sub_pts = points[candidate_indices]
        fit = fit_plane_ransac(
            sub_pts,
            dist_thresh=dist_thresh,
            num_iters=iters,
            normal_constraint_fn=lambda n: abs(float(n[2])) >= cos_thresh,
        )
        if fit is None:
            return mask_out, None

        normal, d, _ = fit
        if normal[2] < 0 and role == "floor":
            normal, d = -normal, -d
        elif normal[2] > 0 and role == "ceiling":
            normal, d = -normal, -d

        # 将全图中满足法线与平面距离双约束的点全部归入该水平面
        all_dist = np.abs(points @ normal + d)
        inliers = (all_dist <= dist_thresh) & (np.abs(normals[:, 2]) >= cos_thresh - 0.07)
        if int(inliers.sum()) < 30:
            return mask_out, None

        inlier_pts = points[inliers]
        plane = PlaneModel(
            plane_id=plane_id,
            role=role,
            normal=normal.tolist(),
            d=float(d),
            inlier_count=int(inliers.sum()),
            bbox_min=inlier_pts.min(axis=0).tolist(),
            bbox_max=inlier_pts.max(axis=0).tolist(),
        )
        return inliers, plane

    def _extract_walls(
        self,
        points: np.ndarray,
        normals: np.ndarray,
        excluded_mask: np.ndarray,
        start_plane_id: int,
    ) -> Tuple[np.ndarray, List[PlaneModel]]:
        """迭代提取竖直主墙面集合（`|nz| < wall_nz_max` 且内点数大于阈值）。"""
        wall_nz_max = float(self.cfg.get("wall_nz_max", 0.25))
        dist_thresh = float(self.cfg.get("wall_dist_thresh", 0.06))
        min_inliers = int(self.cfg.get("wall_min_inliers", 400))
        max_planes = int(self.cfg.get("wall_max_planes", 12))

        wall_mask = np.zeros(points.shape[0], dtype=bool)
        walls: List[PlaneModel] = []

        # 仅在竖直法线点中搜索墙体，避免把水平桌面误当作墙面
        remaining = (~excluded_mask) & (np.abs(normals[:, 2]) <= wall_nz_max)

        for k in range(max_planes):
            rem_idx = np.where(remaining)[0]
            if rem_idx.size < min_inliers:
                break

            fit = fit_plane_ransac(
                points[rem_idx],
                dist_thresh=dist_thresh,
                num_iters=350,
                normal_constraint_fn=lambda n: abs(float(n[2])) <= wall_nz_max,
                seed=100 + k,
            )
            if fit is None:
                break

            normal, d, sub_inliers = fit
            # 同时要求内点法线方向与拟合墙面法线夹角一致，防止穿过垂直家具边缘
            cos_align = np.abs(normals[rem_idx] @ normal)
            strict_sub = sub_inliers & (cos_align >= 0.80)
            if int(strict_sub.sum()) < min_inliers:
                break

            global_inliers = rem_idx[strict_sub]
            inlier_pts = points[global_inliers]
            # 额外高度跨度约束：真正墙体在 Z 轴上应具备足够高度（> 1.0m）
            z_span = float(inlier_pts[:, 2].max() - inlier_pts[:, 2].min())
            remaining[global_inliers] = False
            if z_span < 1.0:
                continue

            wall_mask[global_inliers] = True
            walls.append(
                PlaneModel(
                    plane_id=start_plane_id + len(walls),
                    role="wall",
                    normal=normal.tolist(),
                    d=float(d),
                    inlier_count=int(global_inliers.size),
                    bbox_min=inlier_pts.min(axis=0).tolist(),
                    bbox_max=inlier_pts.max(axis=0).tolist(),
                )
            )

        return wall_mask, walls

    def _segment_superpoints(
        self,
        points: np.ndarray,
        colors: Optional[np.ndarray],
        normals: np.ndarray,
        foreground_mask: np.ndarray,
    ) -> np.ndarray:
        """基于 k-NN 空间邻接 + 法线平滑度 + RGB 颜色差异执行 3D Superpoints 区域生长。"""
        n_total = points.shape[0]
        sp_ids = np.full(n_total, -1, dtype=np.int32)

        fg_idx = np.where(foreground_mask)[0]
        if fg_idx.size == 0:
            return sp_ids

        fg_pts = points[fg_idx]
        fg_nrm = normals[fg_idx]
        fg_col = colors[fg_idx] if colors is not None else None

        k = min(int(self.cfg.get("superpoint_k_neighbors", 16)), max(2, fg_pts.shape[0]))
        radius = float(self.cfg.get("superpoint_spatial_radius", 0.15))
        cos_thresh = float(
            np.cos(np.radians(float(self.cfg.get("superpoint_normal_angle_deg", 25.0))))
        )
        col_thresh = float(self.cfg.get("superpoint_color_thresh", 0.22))
        min_pts = int(self.cfg.get("superpoint_min_points", 20))

        tree = cKDTree(fg_pts)
        dists, nbrs = tree.query(fg_pts, k=k)
        if k == 1:
            dists = dists[:, None]
            nbrs = nbrs[:, None]

        local_sp = np.full(fg_pts.shape[0], -1, dtype=np.int32)
        next_sp_id = 0

        for seed_i in range(fg_pts.shape[0]):
            if local_sp[seed_i] != -1:
                continue

            queue = deque([seed_i])
            local_sp[seed_i] = next_sp_id
            members = [seed_i]
            seed_nrm = fg_nrm[seed_i]
            seed_col = fg_col[seed_i] if fg_col is not None else None

            while queue:
                curr = queue.popleft()
                for dist_j, j in zip(dists[curr], nbrs[curr]):
                    if j < 0 or local_sp[j] != -1 or dist_j > radius:
                        continue
                    # 法线一致性校验（允许正反面绝对点积，防止法线朝向翻转导致过度切碎）
                    if abs(float(np.dot(fg_nrm[j], fg_nrm[curr]))) < cos_thresh:
                        continue
                    if abs(float(np.dot(fg_nrm[j], seed_nrm))) < cos_thresh - 0.10:
                        continue
                    # 颜色平滑性校验（防止紧贴的异色物体在几何上被合入同一超点）
                    if fg_col is not None and seed_col is not None:
                        if float(np.linalg.norm(fg_col[j] - seed_col)) > col_thresh:
                            continue
                    local_sp[j] = next_sp_id
                    members.append(int(j))
                    queue.append(int(j))

            if len(members) < min_pts:
                # 过小碎片回退为 -1，避免污染后续亲和度图
                local_sp[members] = -1
            else:
                next_sp_id += 1

        sp_ids[fg_idx] = local_sp
        return sp_ids

    def run(self, scene: GlobalScenePacket) -> GeometryDecompositionResult:
        """执行完整的 Stage A1 全局几何分解流程。"""
        voxel_size = self.cfg.get("voxel_size")
        points, colors, normals = voxel_downsample_arrays(
            scene.global_points,
            scene.global_colors,
            scene.global_normals,
            voxel_size=float(voxel_size) if voxel_size else 0.0,
        )

        if normals is None or normals.shape[0] != points.shape[0]:
            normals = estimate_normals_pca(
                points, k_neighbors=int(self.cfg.get("normal_max_nn", 30))
            )

        z_vals = points[:, 2]
        z_low_cut = float(np.percentile(z_vals, 30))
        z_high_cut = float(np.percentile(z_vals, 75))
        cos_thresh = float(self.cfg.get("ground_normal_cos_thresh", 0.92))

        # 1) 提取地面（下半区水平法线候选）
        ground_cands = np.where(
            (z_vals <= z_low_cut + 0.35) & (np.abs(normals[:, 2]) >= cos_thresh)
        )[0]
        ground_mask, _ = self._extract_horizontal_plane(
            points, normals, ground_cands, role="floor", plane_id=0
        )

        # 2) 提取天花板（上半区水平法线候选）
        ceiling_mask = np.zeros(points.shape[0], dtype=bool)
        if bool(self.cfg.get("extract_ceiling", True)):
            ceil_cands = np.where(
                (~ground_mask)
                & (z_vals >= z_high_cut - 0.35)
                & (np.abs(normals[:, 2]) >= cos_thresh)
            )[0]
            ceiling_mask, _ = self._extract_horizontal_plane(
                points, normals, ceil_cands, role="ceiling", plane_id=1
            )

        # 3) 提取竖直主墙体平面集合
        wall_mask, walls = self._extract_walls(
            points, normals, excluded_mask=ground_mask | ceiling_mask, start_plane_id=2
        )

        # 4) 对剩余前景物体点生成 3D Superpoints
        fg_mask = ~(ground_mask | ceiling_mask | wall_mask)
        superpoint_ids = self._segment_superpoints(points, colors, normals, fg_mask)

        return GeometryDecompositionResult(
            points=points,
            colors=colors,
            normals=normals,
            ground_mask=ground_mask,
            ceiling_mask=ceiling_mask,
            wall_mask=wall_mask,
            walls=walls,
            superpoint_ids=superpoint_ids,
        )
