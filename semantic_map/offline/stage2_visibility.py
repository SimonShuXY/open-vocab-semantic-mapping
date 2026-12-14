"""路线 A Stage A2：Z-Buffer Splatting 精确可见性投影与多视角超点聚类物体节点判定。

上游输入：
- Stage A1 的 `GeometryDecompositionResult`（全局点云 + 3D Superpoints）
- 逐帧 `FramePacket` + 2D 开放词汇实例分割器 `BaseOpenVocabSegmenter`

下游输出：
- 初始 3D 物体节点列表 `List[ObjectNode]`（含精确 3D 点下标、超点集合、AABB/质心、类别与帧观测记录）
- 候选视角观测表 `Dict[int, List[ViewObservation]]`（供 Stage A3 挑选 Top-K 多样性视角）

核心改进（相比 v1 `map_builder.py`）：
1. **Z-Buffer Splatting 遮挡剔除**：利用 OpenCV `cv2.erode` 对稀疏深度缓冲图做保守最小深度膨胀，
   彻底消除背景墙穿透前景物体的“Bleeding 透射现象”，不再使用会误切半边物体的 `depth > mean_d`；
2. **以 3D Superpoint 为基本聚合单元**：统计多视角 2D 实例掩码与 3D 超点的共视亲和度及同帧
   `cannot_link` 排斥惩罚，经图聚类合并出边界清晰、不粘连的 3D 物体节点。
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Dict, Iterable, List, Tuple

import cv2
import numpy as np

from semantic_map.datasets.base import FramePacket
from semantic_map.offline.schema import (
    GeometryDecompositionResult,
    ObjectNode,
    ViewObservation,
)
from semantic_map.perception.open_vocab_2d import BaseOpenVocabSegmenter, Mask2DInstance


@dataclass
class VisibilityProjectionResult:
    """单帧 Z-Buffer 可见性投影结果。"""

    uv: np.ndarray  # (K, 2) int 可见像素坐标 [u, v]
    point_indices: np.ndarray  # (K,) int 对应全局点云索引
    depths: np.ndarray  # (K,) float64 相机系深度 Z


class ZBufferVisibilityProjector:
    """基于保守深度缓冲膨胀（Z-Buffer Splatting）的精确 3D-2D 可见性投影器。"""

    def __init__(
        self,
        splat_radius_px: int = 2,
        depth_tolerance_m: float = 0.08,
        min_depth_m: float = 0.25,
        max_depth_m: float = 8.0,
    ) -> None:
        self.splat_radius_px = max(0, int(splat_radius_px))
        self.depth_tolerance_m = float(depth_tolerance_m)
        self.min_depth_m = float(min_depth_m)
        self.max_depth_m = float(max_depth_m)

    def project_visible(
        self, points_world: np.ndarray, frame: FramePacket
    ) -> VisibilityProjectionResult:
        """将全局点云投影至单帧图像，并通过最小深度缓冲过滤所有被前景遮挡的背景点。"""
        h, w = frame.rgb.shape[:2]
        T_cw = frame.get_world_to_cam()
        pts_cam = points_world @ T_cw[:3, :3].T + T_cw[:3, 3]
        depths = pts_cam[:, 2]

        in_depth = (depths >= self.min_depth_m) & (depths <= self.max_depth_m)
        if not np.any(in_depth):
            return VisibilityProjectionResult(
                np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=np.float64),
            )

        idx_front = np.where(in_depth)[0]
        p_front = pts_cam[idx_front]
        d_front = depths[idx_front]

        K = frame.intrinsics.get_scaled_K(img_size=(h, w))
        if np.any(np.abs(frame.intrinsics.D) > 1e-8):
            pts_2d, _ = cv2.fisheye.projectPoints(
                objectPoints=np.ascontiguousarray(p_front, dtype=np.float64).reshape(
                    -1, 1, 3
                ),
                rvec=np.zeros((3, 1), dtype=np.float64),
                tvec=np.zeros((3, 1), dtype=np.float64),
                K=K,
                D=frame.intrinsics.D,
            )
            uv_float = pts_2d.reshape(-1, 2)
        else:
            proj = (K @ p_front.T).T
            uv_float = proj[:, :2] / proj[:, 2:3]

        uv_int = np.round(uv_float).astype(int)
        in_img = (
            (uv_int[:, 0] >= 0)
            & (uv_int[:, 0] < w)
            & (uv_int[:, 1] >= 0)
            & (uv_int[:, 1] < h)
        )
        uv_valid = uv_int[in_img]
        idx_valid = idx_front[in_img]
        d_valid = d_front[in_img]

        if uv_valid.shape[0] == 0:
            return VisibilityProjectionResult(uv_valid, idx_valid, d_valid)

        # 构造原始像素级最小深度缓冲图（单像素内写入最近深度）
        inf_val = 1e6
        depth_buf = np.full((h, w), inf_val, dtype=np.float32)
        order = np.argsort(-d_valid)  # 由远及近覆盖，最终每个像素保留最小深度
        depth_buf[uv_valid[order, 1], uv_valid[order, 0]] = d_valid[order].astype(
            np.float32
        )

        # 保守 Z-Buffer Splatting：用局部窗口最小值腐蚀深度图，堵住稀疏点云像素间隙
        if self.splat_radius_px > 0:
            ksize = 2 * self.splat_radius_px + 1
            kernel = np.ones((ksize, ksize), dtype=np.uint8)
            min_depth_buf = cv2.erode(depth_buf, kernel)
        else:
            min_depth_buf = depth_buf

        # 若点自身深度位于邻域最小表面容差 δ 内，则判定为相机真实可见表面点
        vis_mask = d_valid <= (
            min_depth_buf[uv_valid[:, 1], uv_valid[:, 0]] + self.depth_tolerance_m
        )
        return VisibilityProjectionResult(
            uv=uv_valid[vis_mask],
            point_indices=idx_valid[vis_mask],
            depths=d_valid[vis_mask],
        )


def _erode_bool_mask(mask: np.ndarray, erosion_px: int) -> np.ndarray:
    """对单实例布尔掩码向内腐蚀指定像素，避免物体轮廓视差引起背景误染。"""
    if erosion_px <= 0:
        return mask
    ksize = 2 * erosion_px + 1
    kernel = np.ones((ksize, ksize), dtype=np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8) * 255, kernel, iterations=1)
    # 若小目标腐蚀后为空则退回原掩码，防止丢失细小物体
    return (eroded > 0) if np.any(eroded > 0) else mask


class MultiViewObjectClusterer:
    """Stage A2 执行器：融合多帧 2D 实例掩码与 3D 超点，判定独立 3D 物体节点。"""

    def __init__(self, cfg: Dict[str, object]) -> None:
        self.cfg = cfg
        self.projector = ZBufferVisibilityProjector(
            splat_radius_px=int(cfg.get("splat_radius_px", 2)),
            depth_tolerance_m=float(cfg.get("depth_tolerance_m", 0.08)),
            min_depth_m=float(cfg.get("min_depth_m", 0.25)),
            max_depth_m=float(cfg.get("max_depth_m", 8.0)),
        )

    def run(
        self,
        geom: GeometryDecompositionResult,
        frames: Iterable[FramePacket],
        segmenter: BaseOpenVocabSegmenter,
    ) -> Tuple[List[ObjectNode], Dict[int, List[ViewObservation]]]:
        """运行 Z-Buffer 投影与超点共视亲和度图聚类，输出初始 3D 物体节点集合。

        Returns:
            (object_nodes, candidate_views_by_node_id)
        """
        sp_ids = geom.superpoint_ids
        unique_sps = [int(s) for s in np.unique(sp_ids) if s >= 0]
        if not unique_sps:
            return [], {}

        sp_to_pts: Dict[int, np.ndarray] = {
            s: np.where(sp_ids == s)[0] for s in unique_sps
        }

        erosion_px = int(self.cfg.get("mask_erosion_px", 2))
        min_cover_ratio = float(self.cfg.get("min_superpoint_cover_ratio", 0.35))
        merge_thresh = float(self.cfg.get("affinity_merge_threshold", 0.45))
        cannot_link_penalty = float(self.cfg.get("cannot_link_penalty", 0.60))
        min_obj_pts = int(self.cfg.get("min_object_points", 50))

        # 统计量：每个超点的类别加权投票、超点对的同掩码共视次数与异掩码排斥次数
        sp_label_votes: Dict[int, Counter] = defaultdict(Counter)
        sp_visible_count: Counter = Counter()
        co_same: Counter = Counter()
        co_diff: Counter = Counter()
        # 记录每个超点在哪些帧被哪个 2D 实例观测到，后续汇总为物体节点的候选视角
        sp_frame_obs: Dict[int, List[Tuple[int, str, Mask2DInstance, np.ndarray, Tuple[int, int]]]] = defaultdict(list)

        for frame in frames:
            h, w = frame.rgb.shape[:2]
            masks_2d = segmenter.segment_frame(frame)
            if not masks_2d:
                continue

            vis = self.projector.project_visible(geom.points, frame)
            if vis.point_indices.size == 0:
                continue

            vis_sps = sp_ids[vis.point_indices]
            valid_fg = vis_sps >= 0
            if not np.any(valid_fg):
                continue

            fg_uv = vis.uv[valid_fg]
            fg_sps = vis_sps[valid_fg]
            sp_vis_counts_in_frame = Counter(fg_sps.tolist())
            for sp_id in sp_vis_counts_in_frame:
                sp_visible_count[sp_id] += 1

            cam_pos = frame.get_cam_position_world()

            # 为当前帧每个 2D 实例掩码寻找被其充分覆盖的 3D 超点集合
            inst_covered_sps: List[Tuple[Mask2DInstance, List[int]]] = []
            for inst in masks_2d:
                eroded = _erode_bool_mask(inst.mask, erosion_px)
                in_mask = eroded[fg_uv[:, 1], fg_uv[:, 0]]
                if not np.any(in_mask):
                    continue

                hit_counts = Counter(fg_sps[in_mask].tolist())
                covered: List[int] = []
                for sp_id, hit_n in hit_counts.items():
                    vis_n = sp_vis_counts_in_frame[sp_id]
                    if vis_n > 0 and (float(hit_n) / float(vis_n)) >= min_cover_ratio:
                        covered.append(int(sp_id))
                        sp_label_votes[int(sp_id)][inst.label] += float(inst.score) * float(hit_n)
                        sp_frame_obs[int(sp_id)].append(
                            (frame.frame_id, frame.side, inst, cam_pos, (h, w))
                        )
                if covered:
                    inst_covered_sps.append((inst, sorted(set(covered))))

            # 更新共视亲和度：同一 2D 实例覆盖的超点对加正权，同帧不同 2D 实例覆盖的超点对加排斥罚分
            for _, sp_list in inst_covered_sps:
                for i in range(len(sp_list)):
                    for j in range(i + 1, len(sp_list)):
                        co_same[(sp_list[i], sp_list[j])] += 1.0

            for idx_a in range(len(inst_covered_sps)):
                sps_a = inst_covered_sps[idx_a][1]
                for idx_b in range(idx_a + 1, len(inst_covered_sps)):
                    sps_b = inst_covered_sps[idx_b][1]
                    for sa in sps_a:
                        for sb in sps_b:
                            if sa != sb:
                                pair = (sa, sb) if sa < sb else (sb, sa)
                                co_diff[pair] += 1.0

        # 仅保留至少被有效 2D 语义掩码命中的前景超点
        labeled_sps = [s for s in unique_sps if len(sp_label_votes[s]) > 0]
        if not labeled_sps:
            return [], {}

        sp_main_label: Dict[int, str] = {
            s: sp_label_votes[s].most_common(1)[0][0] for s in labeled_sps
        }

        # 使用并查集（Union-Find）按共视亲和度阈值聚类属于同一 3D 物体的超点
        parent = {s: s for s in labeled_sps}

        def _find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for (sa, sb), same_cnt in co_same.items():
            if sa not in parent or sb not in parent:
                continue
            # 不同主类别的超点不合并，防止桌面与桌上的显示器粘连
            if sp_main_label[sa] != sp_main_label[sb]:
                continue
            diff_cnt = co_diff.get((sa, sb), 0.0)
            denom = max(1.0, float(min(sp_visible_count[sa], sp_visible_count[sb])))
            affinity = (same_cnt - cannot_link_penalty * diff_cnt) / denom
            if affinity >= merge_thresh:
                ra, rb = _find(sa), _find(sb)
                if ra != rb:
                    parent[rb] = ra

        groups: Dict[int, List[int]] = defaultdict(list)
        for s in labeled_sps:
            groups[_find(s)].append(s)

        # 为每个合法簇构建 ObjectNode 并汇总候选观测视角
        object_nodes: List[ObjectNode] = []
        candidate_views: Dict[int, List[ViewObservation]] = {}
        node_counter = 1

        for _, group_sps in sorted(groups.items(), key=lambda kv: kv[0]):
            pt_idx = np.concatenate([sp_to_pts[s] for s in group_sps])
            if pt_idx.size < min_obj_pts:
                continue

            merged_votes: Counter = Counter()
            for s in group_sps:
                merged_votes.update(sp_label_votes[s])
            best_label, best_w = merged_votes.most_common(1)[0]
            total_w = sum(merged_votes.values())
            confidence = float(best_w / max(total_w, 1e-6))

            pts_obj = geom.points[pt_idx]
            bbox_min = pts_obj.min(axis=0)
            bbox_max = pts_obj.max(axis=0)
            centroid = pts_obj.mean(axis=0)
            extent = bbox_max - bbox_min

            # 汇总去重该物体在各帧的最佳观测视角候选
            per_frame_best: Dict[Tuple[int, str], ViewObservation] = {}
            for s in group_sps:
                for fid, side, inst, cam_pos, (h, w) in sp_frame_obs[s]:
                    if inst.label != best_label:
                        continue
                    coverage = float(inst.area_px) / float(max(1, h * w))
                    x0, y0, x1, y1 = inst.bbox_xyxy
                    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                    max_d = float(np.hypot(w * 0.5, h * 0.5))
                    centerness = 1.0 - float(np.hypot(cx - w * 0.5, cy - h * 0.5)) / max(
                        max_d, 1e-6
                    )
                    v_dir = cam_pos - centroid
                    v_norm = float(np.linalg.norm(v_dir))
                    v_dir = (v_dir / v_norm) if v_norm > 1e-6 else np.array([0.0, 0.0, 1.0])

                    obs = ViewObservation(
                        frame_id=fid,
                        side=side,
                        score=float(inst.score),
                        coverage=coverage,
                        centerness=max(0.0, centerness),
                        is_border_truncated=inst.is_border_truncated,
                        view_direction=v_dir.tolist(),
                        bbox_xyxy=[float(x0), float(y0), float(x1), float(y1)],
                    )
                    key = (fid, side)
                    if key not in per_frame_best or obs.coverage > per_frame_best[key].coverage:
                        per_frame_best[key] = obs

            views_list = sorted(
                per_frame_best.values(), key=lambda v: v.frame_id
            )
            observed_frames = sorted({v.frame_id for v in views_list})

            object_nodes.append(
                ObjectNode(
                    node_id=node_counter,
                    category=best_label,
                    confidence=confidence,
                    point_indices=pt_idx.tolist(),
                    superpoint_ids=sorted(group_sps),
                    bbox_min=bbox_min.tolist(),
                    bbox_max=bbox_max.tolist(),
                    centroid=centroid.tolist(),
                    extent=extent.tolist(),
                    observed_frame_ids=observed_frames,
                )
            )
            candidate_views[node_counter] = views_list
            node_counter += 1

        return object_nodes, candidate_views
