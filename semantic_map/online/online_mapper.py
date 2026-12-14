"""路线 B 端到端在线单帧流式语义建图总控流水线（Stage B1–B6 编排器）。

核心特性：
- **严格流式接口 `step(frame)`**：每步仅接收当前单帧 `FramePacket`，既可用于公开数据集
  顺序回放，也可直接挂载到 ROS2 实时订阅回调；
- **全程不接触全局点云**：底层通过 `DualLayerSemanticMap` 边走边建；
- **全阶段性能与稳定性埋点**：实时统计分割、净化、关联、体素更新各阶段耗时（ms/frame）、
  有效帧率（FPS）、实例生命周期分布及标签翻转率（Label Flip Rate）。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

from semantic_map.datasets.base import FramePacket, OnlineDatasetAdapter
from semantic_map.mapping.map_builder import MapBuilder
from semantic_map.online.config import OnlineMappingConfig
from semantic_map.online.dual_layer_map import DualLayerSemanticMap, InstanceTrackState
from semantic_map.online.frame_cleaner import FrameCleaner
from semantic_map.online.instance_associator import InstanceAssociator
from semantic_map.perception.online_segmenter import BaseOnlineSegmenter


@dataclass
class OnlineMappingStats:
    """在线流式建图全流程耗时、吞吐率与稳定性统计摘要。"""

    total_input_frames: int = 0
    processed_keyframes: int = 0
    skipped_frames: int = 0
    avg_seg_ms: float = 0.0
    avg_clean_ms: float = 0.0
    avg_assoc_ms: float = 0.0
    avg_map_ms: float = 0.0
    avg_total_ms: float = 0.0
    effective_fps: float = 0.0
    confirmed_instances: int = 0
    tentative_instances: int = 0
    pruned_instances: int = 0
    background_voxels: int = 0
    total_label_flips: int = 0
    label_flip_rate: float = 0.0

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


class OnlineSemanticMapper:
    """路线 B 在线单帧增量语义建图总控类。"""

    def __init__(
        self,
        cfg: OnlineMappingConfig,
        segmenter: BaseOnlineSegmenter,
    ) -> None:
        self.cfg = cfg
        self.segmenter = segmenter
        self.cleaner = FrameCleaner(cfg.cleaner)
        self.associator = InstanceAssociator(cfg.association)
        self.dual_map = DualLayerSemanticMap(cfg.map, cfg.lifecycle, cfg.semantics)

        self._prev_pose: Optional[np.ndarray] = None
        self._step_idx: int = 0
        self._total_input: int = 0
        self._skipped: int = 0

        self._seg_times_ms: List[float] = []
        self._clean_times_ms: List[float] = []
        self._assoc_times_ms: List[float] = []
        self._map_times_ms: List[float] = []

        # 约定底层结构语义标签值（优先取 floor / road 与 wall / building）
        n2v = cfg.semantics.name_to_value
        self._ground_label = n2v.get("floor", n2v.get("road", 1))
        self._bg_struct_label = n2v.get("wall", n2v.get("building", 2))

        self._rerun = None
        if cfg.output.enable_rerun_log:
            self._init_rerun()

    def _init_rerun(self) -> None:
        """可选初始化 Rerun SDK（用于 Colab / 远程 4090 & 5090 无头时序 3D 录屏）。"""
        try:
            import rerun as rr

            out_dir = Path(self.cfg.output.result_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            rr.init("online_semantic_mapping")
            rr.save(str(out_dir / "online_mapping.rrd"))
            self._rerun = rr
        except ImportError:
            print("[OnlineMapper] 未安装 rerun-sdk，已自动跳过 .rrd 录屏（pip install rerun-sdk）。")

    def _log_rerun_step(self, frame: FramePacket) -> None:
        if self._rerun is None:
            return
        rr = self._rerun
        rr.set_time_sequence("keyframe", self._step_idx)
        rr.log("camera/rgb", rr.Image(frame.rgb))
        pts, sems, _ = self.dual_map.export_pointcloud_arrays()
        if pts.shape[0] > 0:
            rr.log("world/semantic_map", rr.Points3D(pts, class_ids=sems))

    def step(self, frame: FramePacket) -> Optional[Dict[str, object]]:
        """处理单个在线流式传感器帧，执行完整 Stage B1–B5 增量更新。

        Returns:
            若该帧被接受为关键帧，返回本帧摘要字典；若因运动变化不足被跳过则返回 None。
        """
        self._total_input += 1
        pose = frame.pose_world_sensor

        # 0) 里程计增量关键帧门控
        if not MapBuilder.is_keyframe(
            self._prev_pose,
            pose,
            self.cfg.keyframe.trans_threshold,
            self.cfg.keyframe.rot_threshold_deg,
        ):
            self._skipped += 1
            return None

        self._prev_pose = pose
        step_idx = self._step_idx

        # 1) Stage B1：2D 独立实例开放词汇分割
        t0 = time.perf_counter()
        masks_2d = self.segmenter.segment(frame)
        t1 = time.perf_counter()

        # 2) Stage B2：单帧局部点云前置地面剥离 + 掩码腐蚀 + MAD 飞点滤除 + 主簇提取
        cleaned = self.cleaner.clean_frame(frame, masks_2d)
        t2 = time.perf_counter()

        # 3) Stage B4：多线索匈牙利跨帧关联 + 三重防粘连护栏
        obs_to_inst = self.associator.associate_and_update(
            observations=cleaned.observations,
            dual_map=self.dual_map,
            step_idx=step_idx,
            sensor_origin=cleaned.sensor_origin_world,
        )
        t3 = time.perf_counter()

        # 4) Stage B3 & B5：底层稀疏背景体素写入、3D Raycasting 自由空间雕刻、生命周期与周期维护
        self.dual_map.background.integrate_points(
            cleaned.ground_points_world, semantic_label=self._ground_label
        )
        self.dual_map.background.integrate_points(
            cleaned.background_points_world, semantic_label=self._bg_struct_label
        )
        self.dual_map.background.update_raycasting(
            sensor_origin=cleaned.sensor_origin_world,
            endpoints_world=cleaned.ray_endpoints_world,
        )
        self.dual_map.update_lifecycle(step_idx)

        interval = max(1, int(self.cfg.map.maintenance_interval))
        if step_idx > 0 and (step_idx % interval == 0):
            self.dual_map.periodic_maintenance(step_idx)
        t4 = time.perf_counter()

        self._seg_times_ms.append((t1 - t0) * 1000.0)
        self._clean_times_ms.append((t2 - t1) * 1000.0)
        self._assoc_times_ms.append((t3 - t2) * 1000.0)
        self._map_times_ms.append((t4 - t3) * 1000.0)

        self._log_rerun_step(frame)
        self._step_idx += 1

        return {
            "step_idx": step_idx,
            "frame_id": frame.frame_id,
            "num_2d_masks": len(masks_2d),
            "num_clean_obs": len(cleaned.observations),
            "obs_to_inst": obs_to_inst,
            "confirmed_instances": len(self.dual_map.get_confirmed_instances()),
        }

    def run_dataset(self, dataset: OnlineDatasetAdapter) -> OnlineMappingStats:
        """流式遍历公开数据集完成全序列在线增量建图（绝不调用全局点云）。"""
        for frame in dataset.iter_frames(
            frame_stride=self.cfg.dataset.frame_stride,
            max_frames=self.cfg.dataset.max_frames,
        ):
            self.step(frame)

        # 序列末尾执行一次最终生命周期结算与碎片整理
        if self._step_idx > 0:
            self.dual_map.periodic_maintenance(self._step_idx)
            self.dual_map.update_lifecycle(self._step_idx)

        return self.get_stats()

    def get_stats(self) -> OnlineMappingStats:
        """汇总在线建图全过程的耗时与稳定性统计指标。"""
        n_kf = max(1, self._step_idx)
        avg_seg = float(np.mean(self._seg_times_ms)) if self._seg_times_ms else 0.0
        avg_clean = float(np.mean(self._clean_times_ms)) if self._clean_times_ms else 0.0
        avg_assoc = float(np.mean(self._assoc_times_ms)) if self._assoc_times_ms else 0.0
        avg_map = float(np.mean(self._map_times_ms)) if self._map_times_ms else 0.0
        avg_total = avg_seg + avg_clean + avg_assoc + avg_map
        fps = 1000.0 / avg_total if avg_total > 1e-6 else 0.0

        all_insts = list(self.dual_map.instances.values())
        confirmed = [x for x in all_insts if x.state == InstanceTrackState.CONFIRMED]
        tentative = [x for x in all_insts if x.state == InstanceTrackState.TENTATIVE]
        pruned = [x for x in all_insts if x.state == InstanceTrackState.PRUNED]

        total_flips = sum(x.label_flip_count for x in all_insts)
        total_updates = sum(max(0, x.obs_count - 1) for x in all_insts)
        flip_rate = float(total_flips) / float(total_updates) if total_updates > 0 else 0.0

        return OnlineMappingStats(
            total_input_frames=self._total_input,
            processed_keyframes=self._step_idx,
            skipped_frames=self._skipped,
            avg_seg_ms=round(avg_seg, 3),
            avg_clean_ms=round(avg_clean, 3),
            avg_assoc_ms=round(avg_assoc, 3),
            avg_map_ms=round(avg_map, 3),
            avg_total_ms=round(avg_total, 3),
            effective_fps=round(fps, 2),
            confirmed_instances=len(confirmed),
            tentative_instances=len(tentative),
            pruned_instances=len(pruned),
            background_voxels=len(self.dual_map.background.point_sum),
            total_label_flips=total_flips,
            label_flip_rate=round(flip_rate, 4),
        )

    def export_outputs(self, output_dir: Optional[str] = None) -> Dict[str, str]:
        """导出最终高精度语义实例点云、ROS2 兼容 `objectInfo.json` 与性能指标报告。"""
        out_root = Path(output_dir or self.cfg.output.result_dir)
        out_root.mkdir(parents=True, exist_ok=True)
        exported: Dict[str, str] = {}

        if self.cfg.output.save_ply:
            exported["ply"] = self.dual_map.export_semantic_instance_ply(
                str(out_root / "online_semantic_instance.ply")
            )
        if self.cfg.output.save_object_info:
            exported["object_info"] = self.dual_map.export_object_info_json(
                str(out_root / "objectInfo.json")
            )
        if self.cfg.output.save_metrics:
            stats_path = out_root / "run_stats.json"
            stats_path.write_text(
                json.dumps(self.get_stats().to_dict(), indent=4, ensure_ascii=False),
                encoding="utf-8",
            )
            exported["stats"] = str(stats_path)
        return exported
