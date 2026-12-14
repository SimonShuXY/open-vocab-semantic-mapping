"""Stage B3 / B5 / B6：双层对象中心增量地图、3D Raycasting 自由空间雕刻与三态生命周期管理。

核心架构设计（彻底摆脱全局点云，且从数据结构上阻断实例粘连）：
1. **底层 `SparseBackgroundVoxelMap`**：仅维护地面、墙面等背景结构与 Log-Odds 占据概率，
   每帧沿视线执行快速 3D Raycasting 自由空间更新，为动态目标（如行走的行人）提供残影擦除依据；
2. **上层 `InstanceNode` 独立对象池**：每个前景物体占据独立槽位，维护独立体素表、
   质量加权贝叶斯类别概率分布、视觉特征滑动均值、Top-3 代表视角与 `cannot_link_ids` 黑名单；
3. **三态生命周期与周期维护**：`TENTATIVE -> CONFIRMED -> PRUNED` 自动过滤瞬时误检鬼影
   与动态残影；周期维护仅合并无 `cannot_link` 约束的破碎碎片，并自动拆分内部出现空间断层的误粘连实例。
"""

from __future__ import annotations

import json
import struct
from collections import deque
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np

from semantic_map.online.config import (
    DualLayerMapConfig,
    LifecycleConfig,
    OnlineSemanticsConfig,
)
from semantic_map.online.frame_cleaner import SingleFrameObservation

VoxelKey = Tuple[int, int, int]


class InstanceTrackState(IntEnum):
    """在线 3D 实例对象三态生命周期。"""

    TENTATIVE = 0  # 暂态观测（未满确认帧数/视差，不进入最终正式地图）
    CONFIRMED = 1  # 已确认稳定实例（正式写入语义地图并对外发布）
    PRUNED = 2     # 已清理（超时鬼影或经 Raycasting 证实已离开的动态目标）


class SparseBackgroundVoxelMap:
    """底层稀疏空间哈希背景体素图（维护地面/墙面结构与 Log-Odds 自由空间占据概率）。"""

    def __init__(self, cfg: DualLayerMapConfig) -> None:
        self.cfg = cfg
        self.voxel_size = float(cfg.bg_voxel_size)
        self.log_odds: Dict[VoxelKey, float] = {}
        self.sem_votes: Dict[VoxelKey, Dict[int, int]] = {}
        self.point_sum: Dict[VoxelKey, np.ndarray] = {}
        self.point_cnt: Dict[VoxelKey, int] = {}

    def _to_keys(self, points: np.ndarray) -> np.ndarray:
        return np.floor(points / self.voxel_size).astype(np.int32)

    def integrate_points(self, points_world: np.ndarray, semantic_label: int) -> None:
        """将当前帧地面或未认领静态背景点写入底层体素图并增加占据 Log-Odds。"""
        if points_world.shape[0] == 0:
            return
        vcoords = self._to_keys(points_world)
        hit_inc = float(self.cfg.raycast_hit_log_odds)

        for pt, vc in zip(points_world, vcoords):
            key: VoxelKey = (int(vc[0]), int(vc[1]), int(vc[2]))
            prev_lo = self.log_odds.get(key, 0.0)
            self.log_odds[key] = min(4.0, prev_lo + hit_inc)

            votes = self.sem_votes.setdefault(key, {})
            votes[semantic_label] = votes.get(semantic_label, 0) + 1

            if key in self.point_sum:
                self.point_sum[key] = self.point_sum[key] + pt
                self.point_cnt[key] += 1
            else:
                self.point_sum[key] = pt.astype(np.float64).copy()
                self.point_cnt[key] = 1

    def update_raycasting(
        self, sensor_origin: np.ndarray, endpoints_world: np.ndarray
    ) -> None:
        """沿传感器光心至测量终点执行 3D 射线步进，衰减射线穿过空间的占据概率。

        说明：射线终点前留出 `1.5 * voxel_size` 安全裕度，避免侵蚀真实物体表面；
        被衰减为负 Log-Odds 的体素随后可通过 `query_free_ratio` 判定动态残影已被清空。
        """
        if not self.cfg.enable_raycasting or endpoints_world.shape[0] == 0:
            return

        n_pts = endpoints_world.shape[0]
        max_rays = max(1, int(self.cfg.raycast_max_rays))
        if n_pts > max_rays:
            step_idx = np.linspace(0, n_pts - 1, max_rays, dtype=int)
            rays_end = endpoints_world[step_idx]
        else:
            rays_end = endpoints_world

        step_len = self.voxel_size * 0.9
        margin = self.voxel_size * 1.5
        miss_dec = float(self.cfg.raycast_miss_log_odds)
        origin = sensor_origin.astype(np.float64)

        for end_pt in rays_end:
            vec = end_pt.astype(np.float64) - origin
            dist = float(np.linalg.norm(vec))
            if dist <= margin * 2.0:
                continue

            n_steps = int((dist - margin) / step_len)
            if n_steps <= 0:
                continue
            ts = np.linspace(step_len, dist - margin, n_steps)
            unit_dir = vec / dist
            sample_pts = origin[None, :] + ts[:, None] * unit_dir[None, :]
            vcoords = np.floor(sample_pts / self.voxel_size).astype(np.int32)

            # 对单条射线穿过的体素去重后执行一次 Log-Odds 自由空间衰减
            seen_on_ray = set()
            for vc in vcoords:
                key: VoxelKey = (int(vc[0]), int(vc[1]), int(vc[2]))
                if key in seen_on_ray:
                    continue
                seen_on_ray.add(key)
                prev_lo = self.log_odds.get(key, 0.0)
                self.log_odds[key] = max(-4.0, prev_lo + miss_dec)

    def query_free_ratio(
        self, points_world: np.ndarray, free_log_odds_thresh: float = -0.45
    ) -> float:
        """查询一组 3D 点所占体素中已被后续射线证实为“自由空闲”的比例（0.0–1.0）。"""
        if points_world.shape[0] == 0:
            return 0.0
        vcoords = self._to_keys(points_world)
        unique_keys = {(int(vc[0]), int(vc[1]), int(vc[2])) for vc in vcoords}
        if not unique_keys:
            return 0.0
        free_cnt = sum(
            1 for k in unique_keys if self.log_odds.get(k, 0.0) <= free_log_odds_thresh
        )
        return float(free_cnt) / float(len(unique_keys))

    def export_occupied_points(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """导出所有仍保持占据状态（`log_odds > 0`）的背景体素质心及其多数投票语义。"""
        pts: List[np.ndarray] = []
        sems: List[int] = []
        for key, lo in self.log_odds.items():
            if lo <= 0.0 or key not in self.point_sum:
                continue
            votes = self.sem_votes.get(key)
            if not votes:
                continue
            best_sem = max(votes.items(), key=lambda kv: kv[1])[0]
            pts.append(self.point_sum[key] / float(self.point_cnt[key]))
            sems.append(int(best_sem))

        if not pts:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        pts_arr = np.vstack(pts).astype(np.float32)
        sems_arr = np.array(sems, dtype=np.int32)
        inst_arr = np.zeros(pts_arr.shape[0], dtype=np.int32)
        return pts_arr, sems_arr, inst_arr


class InstanceNode:
    """上层独立 3D 前景实例对象槽位（抗粘连的核心数据结构）。"""

    def __init__(
        self,
        instance_id: int,
        voxel_size: float,
        initial_obs: SingleFrameObservation,
        step_idx: int,
        sensor_origin: np.ndarray,
        lifecycle_cfg: LifecycleConfig,
    ) -> None:
        self.instance_id = int(instance_id)
        self.voxel_size = float(voxel_size)
        self.voxels: Dict[VoxelKey, Tuple[np.ndarray, int]] = {}
        self.class_weights: Dict[int, float] = {}
        self.current_class_id: int = int(initial_obs.class_id)
        self.label_flip_count: int = 0

        self.obs_count: int = 0
        self.first_seen_step: int = int(step_idx)
        self.last_seen_step: int = int(step_idx)
        self.sensor_positions: List[np.ndarray] = []
        self.feature: Optional[np.ndarray] = None
        self.cannot_link_ids: Set[int] = set()
        self.state: InstanceTrackState = InstanceTrackState.TENTATIVE
        self.top_views: List[Dict[str, object]] = []

        self.update(initial_obs, step_idx, sensor_origin, lifecycle_cfg)

    def _compute_obs_weight(
        self, obs: SingleFrameObservation, lifecycle_cfg: LifecycleConfig
    ) -> float:
        """计算单帧观测的贝叶斯质量权重：w = conf * exp(-alpha * depth) * border_factor。"""
        depth_w = float(np.exp(-lifecycle_cfg.depth_decay_alpha * max(obs.median_depth, 0.0)))
        border_w = (
            lifecycle_cfg.border_truncated_weight if obs.is_border_truncated else 1.0
        )
        return max(1e-4, float(obs.confidence) * depth_w * border_w)

    def update(
        self,
        obs: SingleFrameObservation,
        step_idx: int,
        sensor_origin: np.ndarray,
        lifecycle_cfg: LifecycleConfig,
    ) -> None:
        """将匹配成功的单帧 3D 观测增量融入当前实例对象。"""
        # 1) 增量更新独立体素哈希表（体素内求增量均值，保持点云密度均匀且内存可控）
        pts = obs.points_world
        vcoords = np.floor(pts / self.voxel_size).astype(np.int32)
        for pt, vc in zip(pts, vcoords):
            key: VoxelKey = (int(vc[0]), int(vc[1]), int(vc[2]))
            if key in self.voxels:
                s_vec, cnt = self.voxels[key]
                self.voxels[key] = (s_vec + pt, cnt + 1)
            else:
                self.voxels[key] = (pt.astype(np.float64).copy(), 1)

        # 2) 加权贝叶斯语义概率更新（并统计标签翻转次数用于稳定性评估）
        weight = self._compute_obs_weight(obs, lifecycle_cfg)
        prev_cls = self.current_class_id
        self.class_weights[obs.class_id] = self.class_weights.get(obs.class_id, 0.0) + weight
        new_cls = max(self.class_weights.items(), key=lambda kv: kv[1])[0]
        if self.obs_count > 0 and new_cls != prev_cls:
            self.label_flip_count += 1
        self.current_class_id = int(new_cls)

        # 3) 视觉特征滑动加权更新并重归一化
        if obs.feature is not None and obs.feature.size > 0:
            if self.feature is None:
                self.feature = obs.feature.astype(np.float32).copy()
            else:
                alpha = 0.35 if not obs.is_border_truncated else 0.15
                blended = (1.0 - alpha) * self.feature + alpha * obs.feature
                norm = float(np.linalg.norm(blended))
                self.feature = (blended / norm).astype(np.float32) if norm > 1e-8 else blended

        # 4) 记录观测帧计数、视差位置及 Top-3 代表视角元数据
        self.obs_count += 1
        self.last_seen_step = int(step_idx)
        self.sensor_positions.append(sensor_origin.astype(np.float64).copy())

        self.top_views.append(
            {
                "score": round(weight, 4),
                "frame_id": int(obs.frame_id),
                "side": obs.side,
                "bbox2d_img": [round(v, 1) for v in obs.bbox_xyxy],
            }
        )
        self.top_views.sort(key=lambda item: float(item["score"]), reverse=True)
        self.top_views = self.top_views[:3]

    def absorb(self, other: "InstanceNode") -> None:
        """合并碎片实例（仅在无 cannot_link 冲突且高度重合时由周期维护调用）。"""
        for key, (s_vec, cnt) in other.voxels.items():
            if key in self.voxels:
                cur_s, cur_c = self.voxels[key]
                self.voxels[key] = (cur_s + s_vec, cur_c + cnt)
            else:
                self.voxels[key] = (s_vec.copy(), cnt)

        for cid, w in other.class_weights.items():
            self.class_weights[cid] = self.class_weights.get(cid, 0.0) + w
        self.current_class_id = max(self.class_weights.items(), key=lambda kv: kv[1])[0]

        self.obs_count += other.obs_count
        self.first_seen_step = min(self.first_seen_step, other.first_seen_step)
        self.last_seen_step = max(self.last_seen_step, other.last_seen_step)
        self.sensor_positions.extend(other.sensor_positions)
        self.cannot_link_ids.update(other.cannot_link_ids)
        self.cannot_link_ids.discard(self.instance_id)

        if other.state == InstanceTrackState.CONFIRMED:
            self.state = InstanceTrackState.CONFIRMED

    def get_class_probability(self, class_id: int) -> float:
        total = sum(self.class_weights.values())
        if total <= 0:
            return 0.0
        return float(self.class_weights.get(class_id, 0.0)) / float(total)

    def get_points(self) -> np.ndarray:
        if not self.voxels:
            return np.empty((0, 3), dtype=np.float32)
        pts = [s_vec / float(cnt) for s_vec, cnt in self.voxels.values()]
        return np.vstack(pts).astype(np.float32)

    def get_aabb(self) -> Tuple[np.ndarray, np.ndarray]:
        pts = self.get_points()
        if pts.shape[0] == 0:
            z = np.zeros(3, dtype=np.float32)
            return z, z
        return pts.min(axis=0), pts.max(axis=0)

    def get_aabb_volume(self) -> float:
        lo, hi = self.get_aabb()
        extent = np.maximum(hi - lo, 0.02)
        return float(extent[0] * extent[1] * extent[2])

    def get_centroid(self) -> np.ndarray:
        pts = self.get_points()
        return pts.mean(axis=0) if pts.shape[0] > 0 else np.zeros(3, dtype=np.float32)

    def max_parallax(self) -> float:
        """计算历史观测传感器位置之间的最大基线距离（过滤原地静止重复误检）。"""
        if len(self.sensor_positions) < 2:
            return 0.0
        pos_arr = np.vstack(self.sensor_positions)
        diffs = pos_arr[:, None, :] - pos_arr[None, :, :]
        return float(np.sqrt(np.max(np.sum(diffs * diffs, axis=-1))))


class DualLayerSemanticMap:
    """路线 B 双层对象中心增量语义地图容器（底层稀疏背景体素 + 上层独立实例池）。"""

    def __init__(
        self,
        map_cfg: DualLayerMapConfig,
        lifecycle_cfg: LifecycleConfig,
        semantics_cfg: OnlineSemanticsConfig,
    ) -> None:
        self.map_cfg = map_cfg
        self.lifecycle_cfg = lifecycle_cfg
        self.semantics_cfg = semantics_cfg
        self.dynamic_labels = set(semantics_cfg.dynamic_labels)

        self.background = SparseBackgroundVoxelMap(map_cfg)
        self.instances: Dict[int, InstanceNode] = {}
        self._next_id: int = 1

    def create_instance(
        self,
        obs: SingleFrameObservation,
        step_idx: int,
        sensor_origin: np.ndarray,
    ) -> InstanceNode:
        inst_id = self._next_id
        self._next_id += 1
        node = InstanceNode(
            instance_id=inst_id,
            voxel_size=self.map_cfg.instance_voxel_size,
            initial_obs=obs,
            step_idx=step_idx,
            sensor_origin=sensor_origin,
            lifecycle_cfg=self.lifecycle_cfg,
        )
        self.instances[inst_id] = node
        return node

    def add_cannot_link(self, id_a: int, id_b: int) -> None:
        """为同帧清晰分离的两个实例建立双向共视排斥约束，永久阻止后续误合并。"""
        if id_a == id_b:
            return
        if id_a in self.instances and id_b in self.instances:
            self.instances[id_a].cannot_link_ids.add(id_b)
            self.instances[id_b].cannot_link_ids.add(id_a)

    def get_active_instances(self) -> List[InstanceNode]:
        return [
            inst
            for inst in self.instances.values()
            if inst.state != InstanceTrackState.PRUNED
        ]

    def get_confirmed_instances(self) -> List[InstanceNode]:
        return [
            inst
            for inst in self.instances.values()
            if inst.state == InstanceTrackState.CONFIRMED
        ]

    def update_lifecycle(self, step_idx: int) -> None:
        """执行三态生命周期状态转移：Tentative 晋升、鬼影超时清理与动态残影清除。"""
        lc = self.lifecycle_cfg
        for inst in self.instances.values():
            if inst.state == InstanceTrackState.PRUNED:
                continue

            # 1) 动态物体（或长时间未再观测的实例）Raycasting 自由空间残影检测
            if self.map_cfg.enable_raycasting and step_idx > inst.last_seen_step:
                pts = inst.get_points()
                free_ratio = self.background.query_free_ratio(pts)
                is_dynamic = inst.current_class_id in self.dynamic_labels
                if is_dynamic and free_ratio >= lc.dynamic_free_ratio_thresh:
                    inst.state = InstanceTrackState.PRUNED
                    continue
                # 静态物体若仍处于 Tentative 且空间被穿透超过 75%，大概率是瞬时误检鬼影
                if (
                    inst.state == InstanceTrackState.TENTATIVE
                    and free_ratio >= 0.75
                ):
                    inst.state = InstanceTrackState.PRUNED
                    continue

            # 2) Tentative -> Confirmed 晋升检查（需要足够观测次数、体素规模与观测视差）
            if inst.state == InstanceTrackState.TENTATIVE:
                if (
                    inst.obs_count >= lc.confirm_min_obs
                    and len(inst.voxels) >= lc.confirm_min_voxels
                    and inst.max_parallax() >= lc.confirm_min_parallax
                ):
                    inst.state = InstanceTrackState.CONFIRMED
                elif (step_idx - inst.last_seen_step) >= lc.prune_tentative_age:
                    inst.state = InstanceTrackState.PRUNED

    def periodic_maintenance(self, step_idx: int) -> None:
        """周期性防粘连与防过分裂整理：碎片吸收（严守 cannot_link）+ 空间断层自动拆分。"""
        active = self.get_active_instances()
        # 1) 碎片合并：仅允许同类、无 cannot_link 且体素高度重合的实例吸收合并
        active.sort(key=lambda x: len(x.voxels), reverse=True)
        merged_ids: Set[int] = set()
        for i in range(len(active)):
            a = active[i]
            if a.instance_id in merged_ids or a.state == InstanceTrackState.PRUNED:
                continue
            for j in range(i + 1, len(active)):
                b = active[j]
                if b.instance_id in merged_ids or b.state == InstanceTrackState.PRUNED:
                    continue
                if a.current_class_id != b.current_class_id:
                    continue
                # 严格遵守 2D 共视排斥护栏
                if b.instance_id in a.cannot_link_ids or a.instance_id in b.cannot_link_ids:
                    continue

                overlap = _voxel_set_overlap(a.voxels, b.voxels)
                if overlap >= self.map_cfg.merge_voxel_overlap_thresh:
                    a.absorb(b)
                    b.state = InstanceTrackState.PRUNED
                    merged_ids.add(b.instance_id)

        # 2) 空间断层分裂检测：在粗尺度（4 倍体素，约 12cm 间隙）上判定真正断开的大型块，
        #    避免因单面扫描缝隙或瞬时遮挡误把同一把椅子/书桌切碎
        min_split = self.map_cfg.split_min_cluster_voxels
        for inst in list(self.get_active_instances()):
            if len(inst.voxels) < min_split * 2:
                continue
            comps = _connected_voxel_components_coarse(
                list(inst.voxels.keys()), coarse_factor=4
            )
            large_comps = [c for c in comps if len(c) >= min_split]
            if len(large_comps) < 2:
                continue

            # 保留最大块在原实例，将次级独立大块拆出为新实例并互相标记 cannot_link
            large_comps.sort(key=len, reverse=True)
            keep_keys = set(large_comps[0])
            for extra_keys in large_comps[1:]:
                extra_voxels = {k: inst.voxels[k] for k in extra_keys}
                new_id = self._next_id
                self._next_id += 1
                clone = InstanceNode.__new__(InstanceNode)
                clone.instance_id = new_id
                clone.voxel_size = inst.voxel_size
                clone.voxels = extra_voxels
                clone.class_weights = dict(inst.class_weights)
                clone.current_class_id = inst.current_class_id
                clone.label_flip_count = 0
                clone.obs_count = inst.obs_count
                clone.first_seen_step = inst.first_seen_step
                clone.last_seen_step = step_idx
                clone.sensor_positions = list(inst.sensor_positions)
                clone.feature = inst.feature.copy() if inst.feature is not None else None
                clone.cannot_link_ids = set(inst.cannot_link_ids)
                clone.state = inst.state
                clone.top_views = list(inst.top_views)
                self.instances[new_id] = clone
                self.add_cannot_link(inst.instance_id, new_id)
            inst.voxels = {k: inst.voxels[k] for k in keep_keys}

    def export_pointcloud_arrays(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """合并底层占据背景体素与所有 Confirmed 实例体素，返回 (points, semantics, instance_ids)。"""
        bg_pts, bg_sem, bg_inst = self.background.export_occupied_points()
        pts_parts: List[np.ndarray] = [bg_pts] if bg_pts.shape[0] > 0 else []
        sem_parts: List[np.ndarray] = [bg_sem] if bg_sem.shape[0] > 0 else []
        inst_parts: List[np.ndarray] = [bg_inst] if bg_inst.shape[0] > 0 else []

        for inst in self.get_confirmed_instances():
            ipts = inst.get_points()
            if ipts.shape[0] == 0:
                continue
            pts_parts.append(ipts)
            sem_parts.append(np.full(ipts.shape[0], inst.current_class_id, dtype=np.int32))
            inst_parts.append(np.full(ipts.shape[0], inst.instance_id, dtype=np.int32))

        if not pts_parts:
            return (
                np.empty((0, 3), dtype=np.float32),
                np.empty((0,), dtype=np.int32),
                np.empty((0,), dtype=np.int32),
            )
        return (
            np.vstack(pts_parts).astype(np.float32),
            np.concatenate(sem_parts).astype(np.int32),
            np.concatenate(inst_parts).astype(np.int32),
        )

    def export_semantic_instance_ply(self, output_path: str) -> str:
        """导出带 `(x, y, z, semantic, instance_id)` 属性的二进制小端 PLY（零第三方依赖）。"""
        pts, sems, insts = self.export_pointcloud_arrays()
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        header = (
            "ply\n"
            "format binary_little_endian 1.0\n"
            f"element vertex {pts.shape[0]}\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property uchar semantic\n"
            "property int instance_id\n"
            "end_header\n"
        )
        with open(out, "wb") as f:
            f.write(header.encode("ascii"))
            for p, s, iid in zip(pts, sems, insts):
                f.write(
                    struct.pack(
                        "<fffBi",
                        float(p[0]),
                        float(p[1]),
                        float(p[2]),
                        int(np.clip(s, 0, 255)),
                        int(iid),
                    )
                )
        return str(out)

    def export_object_info_json(self, output_path: str) -> str:
        """导出与现有 ROS2 `semantic_nav_py` 完全兼容的 `objectInfo.json` 实例索引。"""
        val2name = self.semantics_cfg.value_to_name
        grouped: Dict[str, List[Dict[str, object]]] = {}

        for inst in sorted(self.get_confirmed_instances(), key=lambda x: x.instance_id):
            cls_name = val2name.get(inst.current_class_id, f"class_{inst.current_class_id}")
            lo, hi = inst.get_aabb()
            center = ((lo + hi) * 0.5).tolist()
            entry = {
                "ID": f"{cls_name}-{inst.instance_id}",
                "class": cls_name,
                "instance_id": inst.instance_id,
                "location(xyz)": [round(float(v), 4) for v in center],
                "bbox2D": [
                    [round(float(lo[0]), 4), round(float(lo[1]), 4)],
                    [round(float(hi[0]), 4), round(float(hi[1]), 4)],
                ],
                "bbox3D": {
                    "min_bound": [round(float(v), 4) for v in lo],
                    "max_bound": [round(float(v), 4) for v in hi],
                },
                "obs_count": inst.obs_count,
                "num_voxels": len(inst.voxels),
                "cannot_link_ids": sorted(inst.cannot_link_ids),
                "top_views": inst.top_views,
            }
            grouped.setdefault(cls_name, []).append(entry)

        all_kinds_list = [grouped[k] for k in sorted(grouped.keys())]
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(all_kinds_list, indent=4, ensure_ascii=False), encoding="utf-8"
        )
        return str(out)


def _voxel_set_overlap(
    voxels_a: Dict[VoxelKey, Tuple[np.ndarray, int]],
    voxels_b: Dict[VoxelKey, Tuple[np.ndarray, int]],
) -> float:
    """计算两个实例体素集合在 27-邻域容差下的双向重合度（最大值）。"""
    if not voxels_a or not voxels_b:
        return 0.0
    keys_b = set(voxels_b.keys())
    hits = 0
    for vx, vy, vz in voxels_a:
        matched = False
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (vx + dx, vy + dy, vz + dz) in keys_b:
                        matched = True
                        break
                if matched:
                    break
            if matched:
                break
        if matched:
            hits += 1
    return max(hits / float(len(voxels_a)), hits / float(len(voxels_b)))


def _connected_voxel_components_coarse(
    keys: List[VoxelKey], coarse_factor: int = 4
) -> List[List[VoxelKey]]:
    """在粗尺度网格（`coarse_factor` 倍体素步长）上执行 26-邻域 BFS，避免细小扫描空洞导致过分裂。"""
    f = max(1, int(coarse_factor))
    coarse_to_fine: Dict[VoxelKey, List[VoxelKey]] = {}
    for k in keys:
        ck: VoxelKey = (k[0] // f, k[1] // f, k[2] // f)
        coarse_to_fine.setdefault(ck, []).append(k)

    coarse_keys = list(coarse_to_fine.keys())
    coarse_set = set(coarse_keys)
    visited: Set[VoxelKey] = set()
    components: List[List[VoxelKey]] = []
    offsets = [
        (dx, dy, dz)
        for dx in (-1, 0, 1)
        for dy in (-1, 0, 1)
        for dz in (-1, 0, 1)
        if not (dx == 0 and dy == 0 and dz == 0)
    ]
    for ck in coarse_keys:
        if ck in visited:
            continue
        q = deque([ck])
        visited.add(ck)
        fine_comp: List[VoxelKey] = []
        while q:
            cur = q.popleft()
            fine_comp.extend(coarse_to_fine[cur])
            cx, cy, cz = cur
            for dx, dy, dz in offsets:
                nb = (cx + dx, cy + dy, cz + dz)
                if nb in coarse_set and nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        components.append(fine_comp)
    return components
