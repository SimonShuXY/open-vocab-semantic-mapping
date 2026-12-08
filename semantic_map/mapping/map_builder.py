"""三维语义点云融合建图核心模块。

该模块整理自原始 `util/map_builder.py`，严格保留原有核心建图算法逻辑：
- 里程计平移/旋转增量关键帧筛选；
- 鱼眼/针孔相机点云投影与同像素深度最近点保留；
- 单帧 2D 连通域面积过滤与均值深度去噪；
- 多视角语义计数投票（Majority Voting）；
- 地面高度阈值标注与 3D DBSCAN 小簇去噪。

同时完成以下工程规范化与 Bug 修复：
- 使用 `TimestampIndex`（二分查找）替代每次循环全量 `os.listdir` 扫描，并支持最大时间差保护；
- 将硬编码的内外参矩阵解耦至 `CameraRig` 与 `ProjectConfig`，原生支持左/右双目独立外参切换；
- 统一提供 `save_semantic_ply` / `load_semantic_ply` / `load_obj_as_pointcloud` 读写工具。
"""

from __future__ import annotations

import bisect
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
try:
    from tqdm import tqdm
except ImportError:  # 无 tqdm 依赖时优雅降级为透明迭代器

    def tqdm(iterable, **_kwargs):
        return iterable

from semantic_map.config import ProjectConfig
from semantic_map.mapping.camera_model import CameraRig, load_all_odoms


class TimestampIndex:
    """基于有序时间戳数组与二分查找的 O(log M) 图像文件匹配器。"""

    def __init__(
        self,
        directory: str,
        extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    ) -> None:
        self.directory = Path(directory)
        self.timestamps: List[int] = []
        self.filenames: List[str] = []

        if not self.directory.is_dir():
            return

        pairs: List[Tuple[int, str]] = []
        ext_set = {e.lower() for e in extensions}
        for fname in os.listdir(self.directory):
            stem, ext = os.path.splitext(fname)
            if ext.lower() not in ext_set:
                continue
            try:
                ts = int(stem)
            except ValueError:
                continue
            pairs.append((ts, fname))

        pairs.sort(key=lambda item: item[0])
        self.timestamps = [p[0] for p in pairs]
        self.filenames = [p[1] for p in pairs]

    def find_closest(
        self, target_timestamp: int, max_time_diff: Optional[int] = None
    ) -> Optional[str]:
        """查找目录中时间戳最接近 `target_timestamp` 的图像完整路径。

        Args:
            target_timestamp: 目标里程计时间戳整数。
            max_time_diff: 允许的最大绝对时间差；超出时返回 None，设为 None 表示不限制。

        Returns:
            匹配的图像文件完整路径，若目录为空或超差则返回 None。
        """
        if not self.timestamps:
            return None

        pos = bisect.bisect_left(self.timestamps, target_timestamp)
        candidates: List[int] = []
        if pos < len(self.timestamps):
            candidates.append(pos)
        if pos > 0:
            candidates.append(pos - 1)

        best_idx = min(
            candidates, key=lambda idx: abs(self.timestamps[idx] - target_timestamp)
        )
        diff = abs(self.timestamps[best_idx] - target_timestamp)
        if max_time_diff is not None and diff > max_time_diff:
            return None
        return str(self.directory / self.filenames[best_idx])


def load_obj_as_pointcloud(obj_path: str):
    """读取 `.obj` 三角网格并将其顶点（含可选法线与颜色）转换为 Open3D 点云对象。"""
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(obj_path)
    if not mesh.has_vertices():
        raise RuntimeError(f"无法从 {obj_path} 读取网格顶点")
    pcd = o3d.geometry.PointCloud()
    pcd.points = mesh.vertices
    if mesh.has_vertex_normals():
        pcd.normals = mesh.vertex_normals
    if mesh.has_vertex_colors():
        pcd.colors = mesh.vertex_colors
    return pcd


def save_semantic_ply(
    points: np.ndarray, semantics: np.ndarray, output_dir: str, filename: str = "semanticply.ply"
) -> str:
    """将三维坐标 `(N, 3)` 与离散语义标签 `(N,)` 保存为二进制小端 PLY 文件。

    PLY 顶点属性定义：`(x: float32, y: float32, z: float32, semantic: uint8)`。

    Args:
        points: 点云坐标，形状 (N, 3)。
        semantics: 每点对应的语义标签，形状 (N,)，范围 0–255。
        output_dir: 输出目录路径。
        filename: 输出文件名，默认为 `"semanticply.ply"`。

    Returns:
        最终写入的 PLY 文件完整路径。
    """
    from plyfile import PlyData, PlyElement

    if points.shape[0] != semantics.shape[0]:
        raise ValueError(
            f"点云点数 ({points.shape[0]}) 与语义标签长度 ({semantics.shape[0]}) 不一致"
        )

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / filename

    n_pts = points.shape[0]
    vertex_dtype = [
        ("x", "f4"),
        ("y", "f4"),
        ("z", "f4"),
        ("semantic", "u1"),
    ]
    vertex_data = np.empty(n_pts, dtype=vertex_dtype)
    vertex_data["x"] = points[:, 0].astype("f4")
    vertex_data["y"] = points[:, 1].astype("f4")
    vertex_data["z"] = points[:, 2].astype("f4")
    vertex_data["semantic"] = semantics.astype("u1")

    ply_el = PlyElement.describe(vertex_data, "vertex")
    PlyData([ply_el], text=False).write(str(out_path))
    return str(out_path)


def load_semantic_ply(ply_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """读取包含 `semantic` 自定义属性的语义点云 PLY 文件。

    Returns:
        (points, semantics):
        - `points`: (N, 3) float32 坐标数组
        - `semantics`: (N,) uint8 语义标签数组
    """
    from plyfile import PlyData

    plydata = PlyData.read(ply_path)
    vertex = plydata["vertex"].data
    points = np.stack(
        [
            vertex["x"].astype(np.float32),
            vertex["y"].astype(np.float32),
            vertex["z"].astype(np.float32),
        ],
        axis=-1,
    )
    semantics = vertex["semantic"].astype(np.uint8)
    return points, semantics


class MapBuilder:
    """多视角开放词汇三维语义点云融合构建器。"""

    def __init__(
        self,
        cfg: ProjectConfig,
        segmenter,
        camera_rig: Optional[CameraRig] = None,
    ) -> None:
        """初始化语义建图器。

        Args:
            cfg: 顶层项目配置。
            segmenter: 实现 `segment_image(...)` 方法的 2D 语义分割器（如 `GroundedSAMSegmenter`）。
            camera_rig: 可选的预构建相机内外参投影器；为 None 时根据配置自动加载。
        """
        self.cfg = cfg
        self.segmenter = segmenter
        self.camera_rig = camera_rig or CameraRig.from_calibration_file(
            cfg.camera, cfg.data.calibration_path
        )
        self.name_to_value = cfg.semantics.name_to_value
        self.text_prompt = cfg.semantics.build_text_prompt()

    @staticmethod
    def erode_mask(
        mask: np.ndarray, kernel_size: int = 5, iterations: int = 1
    ) -> np.ndarray:
        """对单通道语义掩码执行前景腐蚀，去除物体边缘易产生深度跳变的噪声像素。"""
        bin_mask = (mask > 0).astype(np.uint8) * 255
        kernel = np.ones((kernel_size, kernel_size), np.uint8)
        eroded = cv2.erode(bin_mask, kernel, iterations=iterations)
        out = np.zeros_like(mask)
        out[eroded == 255] = mask[eroded == 255]
        return out

    @staticmethod
    def is_keyframe(
        prev_pose: Optional[np.ndarray],
        curr_pose: np.ndarray,
        trans_threshold: float,
        rot_threshold_deg: float,
    ) -> bool:
        """根据相邻位姿间的平移距离与旋转角度判断是否触发新关键帧。

        利用相对位姿 $\\Delta T = T_{\\text{prev}}^{-1} T_{\\text{curr}}$ 计算平移范数与
        由旋转矩阵迹推导的轴角大小：
            $$\\Delta \\theta = \\arccos\\left(\\operatorname{clip}\\left(\\frac{\\operatorname{tr}(R) - 1}{2}, -1, 1\\right)\\right)$$
        """
        if prev_pose is None:
            return True

        delta = np.linalg.inv(prev_pose) @ curr_pose
        trans = float(np.linalg.norm(delta[:3, 3]))
        rot = delta[:3, :3]
        cos_angle = float(np.clip((np.trace(rot) - 1.0) * 0.5, -1.0, 1.0))
        angle_deg = float(np.degrees(np.arccos(cos_angle)))
        return (trans > trans_threshold) or (angle_deg > rot_threshold_deg)

    def filter_by_mask_components_depth(
        self,
        points: np.ndarray,
        uv: np.ndarray,
        idxs: np.ndarray,
        depth: np.ndarray,
        value_mask: np.ndarray,
        min_cluster_size: Optional[int] = None,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[int, List[Dict[str, object]]]]:
        """对单帧投影结果执行 2D 连通域面积过滤与均值深度去噪。

        算法步骤（与原始实现保持一致）：
        1. 遍历非排除结构类（默认跳过 background / floor / wall）的每个前景语义标签；
        2. 在 2D 语义掩码上提取连通域，剔除落入投影点数少于 `min_cluster_size` 的碎片连通域；
        3. 计算该连通域内所有投影点的平均深度 `mean_d`，剔除 `depth > mean_d` 的过深背景透射点；
        4. 记录剩余前景点的平均深度和三维质心坐标，用于后续 3D 实例视角回溯。

        Returns:
            (kept_labels, kept_global_idxs, component_details)
        """
        min_pts = (
            min_cluster_size
            if min_cluster_size is not None
            else self.cfg.mapping.component_min_points
        )
        excluded = set(self.cfg.semantics.depth_filter_exclude_values)

        orig_lbls = value_mask[uv[:, 1], uv[:, 0]]
        new_lbls = orig_lbls.copy()
        results: Dict[int, List[Dict[str, object]]] = {}

        for semantic in np.unique(orig_lbls):
            sem_int = int(semantic)
            if sem_int in excluded:
                continue

            bw = (value_mask == sem_int).astype(np.uint8)
            n_labels, comp_img = cv2.connectedComponents(bw)

            comp_infos: List[Dict[str, object]] = []
            for comp_id in range(1, n_labels):
                mask_comp_uv = comp_img[uv[:, 1], uv[:, 0]] == comp_id
                if int(mask_comp_uv.sum()) < min_pts:
                    new_lbls[mask_comp_uv] = 0
                    continue

                depths_comp = depth[mask_comp_uv]
                mean_d = float(depths_comp.mean())

                # 剔除深度大于该连通域平均深度的远景透射点
                over_mask = mask_comp_uv & (depth > mean_d)
                new_lbls[over_mask] = 0

                keep_mask = mask_comp_uv & (depth <= mean_d)
                if int(keep_mask.sum()) == 0:
                    continue

                avg_d = float(depth[keep_mask].mean())
                avg_coord = points[idxs[keep_mask]].mean(axis=0).tolist()
                comp_infos.append(
                    {
                        "component_id": int(comp_id),
                        "avg_depth": avg_d,
                        "avg_coord": avg_coord,
                    }
                )

            if comp_infos:
                results[sem_int] = comp_infos

        keep_proj = new_lbls != 0
        return orig_lbls[keep_proj], idxs[keep_proj], results

    @staticmethod
    def filter_small_clusters(
        points: np.ndarray,
        semantics: np.ndarray,
        eps: float = 0.3,
        min_samples: int = 100,
        min_cluster_size: int = 200,
        background_label: int = 0,
    ) -> np.ndarray:
        """按语义类别分别运行 3D DBSCAN 聚类，剔除孤立噪声点与过小离群簇。

        Args:
            points: 全局点云坐标，形状 (N, 3)。
            semantics: 初始语义标签数组，形状 (N,)。
            eps: DBSCAN 邻域搜索半径（米）。
            min_samples: DBSCAN 最小核心点邻域数量。
            min_cluster_size: 保留连通簇所需的最少点数。
            background_label: 被剔除点重标后的背景标签值（默认 0）。

        Returns:
            new_sem: 去噪后的语义标签数组，形状 (N,)。
        """
        import open3d as o3d

        new_sem = semantics.copy()
        for lbl in np.unique(semantics):
            if int(lbl) == background_label:
                continue

            idxs = np.where(semantics == lbl)[0]
            if idxs.size == 0:
                continue

            object_pcd = o3d.geometry.PointCloud(
                o3d.utility.Vector3dVector(points[idxs])
            )
            clabels = np.array(
                object_pcd.cluster_dbscan(
                    eps=eps, min_points=min_samples, print_progress=False
                )
            )
            print(f"[MapBuilder] 类别 {int(lbl)} DBSCAN 聚类完成，最大簇 ID: {clabels.max()}")

            for cl in np.unique(clabels):
                mask = clabels == cl
                count = int(np.count_nonzero(mask))
                if cl == -1 or count < min_cluster_size:
                    new_sem[idxs[mask]] = background_label

        return new_sem

    def _process_single_camera_view(
        self,
        points: np.ndarray,
        pose: np.ndarray,
        frame_id: int,
        image_index: TimestampIndex,
        side: str,
        votes: np.ndarray,
        frameid2info: Dict[str, Dict[int, List[Dict[str, object]]]],
    ) -> bool:
        """处理单个相机视角（left 或 right）：时间戳匹配 → 2D 分割 → 3D 投影 → 累加投票。"""
        img_path = image_index.find_closest(
            frame_id, max_time_diff=self.cfg.camera.max_time_diff
        )
        if img_path is None or not os.path.exists(img_path):
            return False

        value_mask = self.segmenter.segment_image(
            image_path=img_path,
            mask_output_dir=self.cfg.data.output_mask_dir,
            text_prompt=self.text_prompt,
            name_to_value=self.name_to_value,
            frame_id=frame_id,
            side=side,
        )
        if value_mask is None:
            return False

        if self.cfg.mapping.enable_mask_erosion:
            value_mask = self.erode_mask(
                value_mask,
                kernel_size=self.cfg.mapping.erosion_kernel_size,
                iterations=self.cfg.mapping.erosion_iterations,
            )

        h, w = value_mask.shape[:2]
        uv, idxs, depth = self.camera_rig.project_points_to_image(
            points_world=points,
            pose_base2world=pose,
            img_size=(h, w),
            side=side,
        )
        if uv.shape[0] == 0:
            return False

        lbls, filtered_idxs, cluster_details = self.filter_by_mask_components_depth(
            points, uv, idxs, depth, value_mask
        )
        frameid2info[f"{frame_id}_{side}"] = cluster_details

        # 仅对非背景标签（> 0）累加多视角投票
        mask_nonzero = lbls > 0
        votes[filtered_idxs[mask_nonzero], lbls[mask_nonzero]] += 1
        return True

    def fuse_semantics_to_pointcloud(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[int, List[Dict[str, object]]]]]:
        """执行端到端多视角语义点云融合流程。

        Returns:
            (points, semantics, frameid2info):
            - `points`: (N, 3) 全局点云坐标
            - `semantics`: (N,) int32 融合并去噪后的每点语义标签
            - `frameid2info`: 关键帧 ID（如 `"<ts>_left"`）到该帧前景连通域 3D 质心信息的映射
        """
        import open3d as o3d

        # 1) 加载全局点云与位姿序列
        pcd = o3d.io.read_point_cloud(self.cfg.data.pointcloud_path)
        points = np.asarray(pcd.points)
        n_pts = points.shape[0]
        if n_pts == 0:
            raise RuntimeError(f"点云为空或读取失败: {self.cfg.data.pointcloud_path}")

        max_label = max(self.name_to_value.values())
        votes = np.zeros((n_pts, max_label + 1), dtype=np.int32)

        all_odoms = load_all_odoms(self.cfg.data.pose_dir)
        left_index = TimestampIndex(self.cfg.data.left_image_dir)
        right_index = (
            TimestampIndex(self.cfg.data.right_image_dir)
            if (self.cfg.camera.use_right_camera and self.cfg.data.right_image_dir)
            else None
        )

        # 2) 遍历位姿序列，对满足运动阈值的关键帧执行语义投影投票
        ignored_frames = 0
        prev_pose: Optional[np.ndarray] = None
        frameid2info: Dict[str, Dict[int, List[Dict[str, object]]]] = {}

        for frame_id, pose in tqdm(all_odoms, desc="Fusing semantics on keyframes"):
            if not self.is_keyframe(
                prev_pose,
                pose,
                self.cfg.mapping.trans_threshold,
                self.cfg.mapping.rot_threshold_deg,
            ):
                ignored_frames += 1
                continue

            prev_pose = pose
            processed_left = self._process_single_camera_view(
                points, pose, frame_id, left_index, "left", votes, frameid2info
            )
            processed_right = False
            if right_index is not None:
                processed_right = self._process_single_camera_view(
                    points, pose, frame_id, right_index, "right", votes, frameid2info
                )

            if not (processed_left or processed_right):
                ignored_frames += 1

        print(f"[MapBuilder] 共跳过非关键帧/无效帧: {ignored_frames}")

        # 3) 多数投票决出每个点的最优语义标签（无投票则保持背景 0）
        best_labels = votes.argmax(axis=1)
        best_counts = votes.max(axis=1)
        semantics = np.zeros(n_pts, dtype=np.int32)
        mask_voted = best_counts > 0
        semantics[mask_voted] = best_labels[mask_voted]

        # 4) 基于高度阈值对地面点进行后处理标注（保留原始地面规则，阈值可配置）
        floor_label = self.name_to_value.get("floor", 1)
        floor_idx = np.where(points[:, 2] <= self.cfg.mapping.floor_z_threshold)[0]
        semantics[floor_idx] = floor_label

        # 5) 3D DBSCAN 小簇去噪，消除孤立误检杂点
        semantics = self.filter_small_clusters(
            points=points,
            semantics=semantics,
            eps=self.cfg.mapping.filter_dbscan_eps,
            min_samples=self.cfg.mapping.filter_dbscan_min_samples,
            min_cluster_size=self.cfg.mapping.filter_min_cluster_size,
            background_label=0,
        )

        return points, semantics, frameid2info
