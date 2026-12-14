"""Stage B4：多线索匈牙利跨帧关联与三重防粘连门控模块。

核心抗粘连机制：
1. **体素级双向重合度（`compute_voxel_overlap`）**：在实例体素 27-邻域下直接评估真实点云
   重合比例，取代极易交叉误合并的粗糙 AABB IoU；
2. **多线索混合相似度 + 匈牙利一对一匹配**：综合体素重合（`weight_geo`）、视觉外观余弦
   （`weight_vis`）与历史贝叶斯语义概率（`weight_sem`），借助 `linear_sum_assignment` 避免多对一吞并；
3. **三重防粘连护栏**：
   - 护栏 1（2D 共视排斥 `cannot_link`）：同帧中清晰分离的 2D 掩码对应的历史实例双向写入黑名单；
   - 护栏 2（合并体积暴增门控）：阻止合并会导致 AABB 体积异常暴增的擦边误关联；
   - 护栏 3（周期性维护与断层拆分，在 `DualLayerSemanticMap.periodic_maintenance` 中协同执行）。
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment

from semantic_map.online.config import AssociationConfig
from semantic_map.online.dual_layer_map import DualLayerSemanticMap, InstanceNode, VoxelKey
from semantic_map.online.frame_cleaner import SingleFrameObservation


def compute_mask_iou_2d(mask_a: np.ndarray, mask_b: np.ndarray) -> float:
    """计算两个同尺寸 2D 布尔掩码的交并比（IoU）。"""
    inter = int(np.count_nonzero(mask_a & mask_b))
    if inter == 0:
        return 0.0
    union = int(np.count_nonzero(mask_a | mask_b))
    return float(inter) / float(max(union, 1))


def compute_voxel_overlap(
    obs_points: np.ndarray, inst_node: InstanceNode, dilation: int = 1
) -> float:
    """计算单帧观测点云与历史实例在体素邻域容差内的双向重合比例（0.0–1.0）。"""
    if obs_points.shape[0] == 0 or not inst_node.voxels:
        return 0.0

    vcoords = np.floor(obs_points / inst_node.voxel_size).astype(np.int32)
    obs_keys = {(int(vc[0]), int(vc[1]), int(vc[2])) for vc in vcoords}
    if not obs_keys:
        return 0.0

    inst_keys = set(inst_node.voxels.keys())
    d = max(0, int(dilation))
    obs_hits = 0
    matched_inst_keys = set()

    for vx, vy, vz in obs_keys:
        hit_any = False
        for dx in range(-d, d + 1):
            for dy in range(-d, d + 1):
                for dz in range(-d, d + 1):
                    nb: VoxelKey = (vx + dx, vy + dy, vz + dz)
                    if nb in inst_keys:
                        hit_any = True
                        matched_inst_keys.add(nb)
        if hit_any:
            obs_hits += 1

    ratio_obs = float(obs_hits) / float(len(obs_keys))
    ratio_inst = float(len(matched_inst_keys)) / float(len(inst_keys))
    return max(ratio_obs, ratio_inst)


def _cosine_sim(f1: np.ndarray | None, f2: np.ndarray | None) -> float:
    if f1 is None or f2 is None or f1.shape != f2.shape or f1.size == 0:
        return 0.0
    denom = float(np.linalg.norm(f1) * np.linalg.norm(f2))
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(f1, f2) / denom, 0.0, 1.0))


def _combined_aabb_volume(obs_points: np.ndarray, inst_node: InstanceNode) -> float:
    inst_lo, inst_hi = inst_node.get_aabb()
    obs_lo = obs_points.min(axis=0)
    obs_hi = obs_points.max(axis=0)
    lo = np.minimum(inst_lo, obs_lo)
    hi = np.maximum(inst_hi, obs_hi)
    ext = np.maximum(hi - lo, 0.02)
    return float(ext[0] * ext[1] * ext[2])


class InstanceAssociator:
    """多线索跨帧实例关联器（集成匈牙利一对一匹配与防粘连护栏）。"""

    def __init__(self, cfg: AssociationConfig) -> None:
        self.cfg = cfg

    def associate_and_update(
        self,
        observations: List[SingleFrameObservation],
        dual_map: DualLayerSemanticMap,
        step_idx: int,
        sensor_origin: np.ndarray,
    ) -> Dict[int, int]:
        """将当前帧所有单帧 3D 实例观测关联至双层地图对象池并执行增量更新。

        Returns:
            obs_to_inst_id: 字典 `{obs_2d_idx: matched_or_created_instance_id}`。
        """
        if not observations:
            return {}

        active_instances = dual_map.get_active_instances()
        obs_to_inst: Dict[int, int] = {}

        if not active_instances:
            for obs in observations:
                node = dual_map.create_instance(obs, step_idx, sensor_origin)
                obs_to_inst[obs.obs_2d_idx] = node.instance_id
            self._register_cannot_links(observations, obs_to_inst, dual_map)
            return obs_to_inst

        # 1) 构建 (K, M) 混合相似度矩阵
        n_obs = len(observations)
        n_inst = len(active_instances)
        sim_matrix = np.zeros((n_obs, n_inst), dtype=np.float64)
        overlap_matrix = np.zeros((n_obs, n_inst), dtype=np.float64)

        for k, obs in enumerate(observations):
            obs_centroid = obs.points_world.mean(axis=0)
            for j, inst in enumerate(active_instances):
                # 快速空间粗筛：中心距过大直接跳过精细体素比较
                if float(np.linalg.norm(obs_centroid - inst.get_centroid())) > 2.5:
                    continue

                geo_ov = compute_voxel_overlap(
                    obs.points_world, inst, dilation=self.cfg.voxel_neighbor_dilation
                )
                overlap_matrix[k, j] = geo_ov
                # 硬几何门控：零体素邻接重叠时不靠外观相似强行拉郎配
                if geo_ov <= 0.02:
                    continue

                vis_sim = _cosine_sim(obs.feature, inst.feature)
                sem_prob = inst.get_class_probability(obs.class_id)
                score = (
                    self.cfg.weight_geo * geo_ov
                    + self.cfg.weight_vis * vis_sim
                    + self.cfg.weight_sem * sem_prob
                )
                sim_matrix[k, j] = score

        # 2) 匈牙利算法一对一最优匹配（避免同帧两个相邻物体被同时塞入同一个历史实例）
        row_ind, col_ind = linear_sum_assignment(-sim_matrix)
        matched_obs_set = set()

        for r, c in zip(row_ind, col_ind):
            score = float(sim_matrix[r, c])
            if score < self.cfg.min_match_score:
                continue

            obs = observations[r]
            inst = active_instances[c]
            geo_ov = float(overlap_matrix[r, c])

            # 护栏 2 — 合并体积暴增门控：若完整观测导致历史实例体积异常膨胀且重叠不高，则拒绝合并
            old_vol = inst.get_aabb_volume()
            new_vol = _combined_aabb_volume(obs.points_world, inst)
            if (
                inst.obs_count >= 2
                and not obs.is_border_truncated
                and geo_ov < 0.45
                and (new_vol / max(old_vol, 1e-4)) > self.cfg.max_volume_growth_ratio
            ):
                continue

            inst.update(obs, step_idx, sensor_origin, dual_map.lifecycle_cfg)
            obs_to_inst[obs.obs_2d_idx] = inst.instance_id
            matched_obs_set.add(r)

        # 3) 未匹配观测初始化为独立新实例
        for k, obs in enumerate(observations):
            if k not in matched_obs_set:
                node = dual_map.create_instance(obs, step_idx, sensor_origin)
                obs_to_inst[obs.obs_2d_idx] = node.instance_id

        # 4) 护栏 1 — 同帧 2D 共视排斥约束（Cannot-Link）登记
        self._register_cannot_links(observations, obs_to_inst, dual_map)
        return obs_to_inst

    def _register_cannot_links(
        self,
        observations: List[SingleFrameObservation],
        obs_to_inst: Dict[int, int],
        dual_map: DualLayerSemanticMap,
    ) -> None:
        """若同帧内两个 2D 实例掩码互不重叠，则为它们对应的 3D 实例写入双向 cannot_link。"""
        if not self.cfg.enable_cannot_link or len(observations) < 2:
            return

        for i in range(len(observations)):
            for j in range(i + 1, len(observations)):
                oa, ob = observations[i], observations[j]
                id_a = obs_to_inst.get(oa.obs_2d_idx)
                id_b = obs_to_inst.get(ob.obs_2d_idx)
                if id_a is None or id_b is None or id_a == id_b:
                    continue
                if compute_mask_iou_2d(oa.mask_2d, ob.mask_2d) <= self.cfg.cannot_link_max_mask_iou:
                    dual_map.add_cannot_link(id_a, id_b)
