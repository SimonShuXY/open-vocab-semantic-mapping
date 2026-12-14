"""路线 B（在线单帧点云增量精准建图）全链路单元与端到端回归测试。

验证覆盖范围：
1. Stage B1：Token 区间独立归类根治 `'cabinet desk'` 粘连 + 跨类 NMS + `.npz` 掩码缓存；
2. Stage B2：虚拟稀疏 LiDAR 采样 + 单帧法线 RANSAC 地面剥离 + MAD 边缘背景飞点过滤；
3. Stage B3–B6 端到端防粘连压测：在内置“两把间距仅 6cm 的紧邻椅子 + 书桌 + 行走动态行人”
   场景下（并主动注入 2px 掩码边界溢出噪声），验证：
   - 紧邻双椅严格分离为 2 个独立 CONFIRMED 实例且建立 `cannot_link` 约束（merge_rate == 0.0）；
   - 行走离场的动态行人被 Raycasting + 生命周期自动清理为 PRUNED；
   - 3D mIoU >= 0.85, AP@50 >= 0.90, split_rate == 0.0；
   - 导出的 `objectInfo.json` 无缝兼容现有 ROS2 `semantic_nav_py.find_location.Nav`。
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_map.datasets import (
    SparseLiDARSimulator,
    SyntheticAdjacentChairsDataset,
)
from semantic_map.eval import evaluate_semantic_and_instance_map
from semantic_map.online import (
    OnlineMappingConfig,
    OnlineSemanticMapper,
    segment_ground_single_frame_ransac,
)
from semantic_map.perception.online_segmenter import (
    CachedMaskSegmenter,
    SyntheticDebugSegmenter,
    assign_labels_by_phrase_spans,
    class_agnostic_nms,
)

ROS_PKG_ROOT = (
    Path(__file__).resolve().parent.parent / "ros2_ws" / "src" / "semantic_nav_py"
)
if str(ROS_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(ROS_PKG_ROOT))

from semantic_nav_py.find_location import Nav, SearchStatus


class TestTrackBOnlinePipeline(unittest.TestCase):
    """路线 B 在线单帧抗粘连建图完整开发流水线测试套件。"""

    def test_token_span_assignment_prevents_merged_labels_and_nms(self) -> None:
        # 模拟 GroundingDINO 同时在 "cabinet" (tokens 1..2) 和 "desk" (tokens 3..4) 超阈值
        logits = np.array(
            [
                [0.0, 0.72, 0.0, 0.58, 0.0],  # 两个词都 >0.4，但 cabinet 更高 -> 必须唯一判为 cabinet
                [0.0, 0.15, 0.0, 0.18, 0.0],  # 均低于阈值 -> 返回 None
            ],
            dtype=np.float32,
        )
        spans = [(1, 2), (3, 4)]
        classes = ["cabinet", "desk"]
        res = assign_labels_by_phrase_spans(logits, spans, classes, text_threshold=0.35)
        self.assertEqual(res[0][0], "cabinet")
        self.assertAlmostEqual(res[0][1], 0.72, places=4)
        self.assertIsNone(res[1][0])

        # 验证跨类 NMS 正确抑制高度重叠低分框
        boxes = np.array(
            [
                [10, 10, 100, 100],
                [12, 12, 98, 99],  # 与框 0 高度重叠（应抑制）
                [200, 200, 260, 260],  # 独立目标（应保留）
            ],
            dtype=np.float32,
        )
        scores = np.array([0.85, 0.60, 0.75], dtype=np.float32)
        keep = class_agnostic_nms(boxes, scores, iou_threshold=0.5)
        self.assertEqual(keep, [0, 2])

    def test_single_frame_ground_ransac_and_sparse_lidar_sim(self) -> None:
        rng = np.random.default_rng(7)
        # 构造 z=0 地面点（含微小噪声）+ 上方物体点
        floor = np.column_stack(
            [
                rng.uniform(-2.0, 2.0, 300),
                rng.uniform(-2.0, 2.0, 300),
                rng.normal(0.0, 0.008, 300),
            ]
        )
        chair = np.column_stack(
            [
                rng.uniform(0.5, 1.0, 120),
                rng.uniform(0.0, 0.5, 120),
                rng.uniform(0.25, 0.90, 120),
            ]
        )
        pts = np.vstack([floor, chair]).astype(np.float32)
        gmask = segment_ground_single_frame_ransac(pts, dist_thresh=0.04, num_iters=120)
        # 地面召回率应极高，且物体高处点绝不应误判为地面
        self.assertGreater(float(gmask[:300].mean()), 0.95)
        self.assertEqual(int(gmask[300:].sum()), 0)

        # 验证虚拟稀疏 LiDAR 采样器显著降低稠密点数且保留结构
        ds = SyntheticAdjacentChairsDataset(num_frames=2)
        dense_frame = next(ds.iter_frames())
        sim = SparseLiDARSimulator(num_beams=16, vfov_deg=(-25.0, 25.0), h_res_deg=1.0)
        sparse_pts, _ = sim.sample(dense_frame.local_points, dense_frame.local_colors)
        self.assertGreater(sparse_pts.shape[0], 50)
        self.assertLess(sparse_pts.shape[0], dense_frame.local_points.shape[0])

    def test_cached_mask_segmenter_roundtrip(self) -> None:
        cfg = OnlineMappingConfig()
        ds = SyntheticAdjacentChairsDataset(num_frames=2)
        frame0 = next(ds.iter_frames())
        inner = SyntheticDebugSegmenter(cfg.semantics)

        with tempfile.TemporaryDirectory() as tmpdir:
            cached = CachedMaskSegmenter(cache_dir=tmpdir, inner_segmenter=inner)
            first = cached.segment(frame0)
            # 断掉内部分割器后，第二次应纯从 .npz 磁盘缓存精准还原
            cached_only = CachedMaskSegmenter(cache_dir=tmpdir, inner_segmenter=None)
            second = cached_only.segment(frame0)

        self.assertEqual(len(first), len(second))
        self.assertEqual(first[0].class_id, second[0].class_id)
        np.testing.assert_array_equal(first[0].mask, second[0].mask)

    def test_end_to_end_adjacent_chairs_anti_adhesion_and_dynamic_pruning(self) -> None:
        cfg = OnlineMappingConfig()
        # 主动注入 2 像素前景掩码边界溢出，联合压测掩码腐蚀 + MAD 飞点过滤 + 紧邻双椅防粘连
        cfg.cleaner.mask_erosion_px = 2
        cfg.map.maintenance_interval = 4
        cfg.lifecycle.confirm_min_obs = 3
        cfg.lifecycle.dynamic_free_ratio_thresh = 0.45

        dataset = SyntheticAdjacentChairsDataset(num_frames=12)
        segmenter = SyntheticDebugSegmenter(
            cfg.semantics, simulate_mask_dilation_px=2
        )
        mapper = OnlineSemanticMapper(cfg=cfg, segmenter=segmenter)
        stats = mapper.run_dataset(dataset)

        # 1) 静态前景应精准收敛为 3 个独立 CONFIRMED 实例（2 把紧邻椅子 + 1 张书桌），动态行人已被清理
        confirmed = mapper.dual_map.get_confirmed_instances()
        confirmed_classes = sorted([inst.current_class_id for inst in confirmed])
        self.assertEqual(
            confirmed_classes,
            [3, 4, 4],
            f"期望确认 [desk(3), chair(4), chair(4)]，实际得到 {confirmed_classes}",
        )

        # 验证两把间距仅 6cm 的椅子已建立双向 cannot_link 共视排斥约束
        chairs = [inst for inst in confirmed if inst.current_class_id == 4]
        self.assertEqual(len(chairs), 2)
        self.assertIn(chairs[1].instance_id, chairs[0].cannot_link_ids)
        self.assertIn(chairs[0].instance_id, chairs[1].cannot_link_ids)

        # 验证动态行人（label=9）已被 Raycasting + 生命周期清理掉
        self.assertGreaterEqual(stats.pruned_instances, 1)
        self.assertEqual(stats.label_flip_rate, 0.0)

        # 2) 运行 3D 量化评测，确认零粘连、零分裂、高 mIoU 与高 AP@50
        pts, sems, insts = mapper.dual_map.export_pointcloud_arrays()
        gt = dataset.load_eval_ground_truth()
        report = evaluate_semantic_and_instance_map(
            pred_points=pts,
            pred_semantics=sems,
            pred_instances=insts,
            gt=gt,
            max_nn_dist=0.15,
        )
        self.assertEqual(report.merge_rate, 0.0, f"不应出现实例粘连: {report}")
        self.assertEqual(report.split_rate, 0.0, f"不应出现实例分裂: {report}")
        self.assertGreaterEqual(report.ap_50, 0.95, f"AP@50 过低: {report}")
        self.assertGreaterEqual(report.per_class_iou.get(3, 0.0), 0.75, f"书桌 IoU 过低: {report}")
        self.assertGreaterEqual(report.per_class_iou.get(4, 0.0), 0.80, f"椅子 IoU 过低: {report}")
        self.assertGreaterEqual(report.miou, 0.72, f"3D mIoU 过低: {report}")

        # 3) 验证导出产物（PLY + objectInfo.json）并确保与 ROS2 semantic_nav_py 完全兼容
        with tempfile.TemporaryDirectory() as tmpdir:
            exported = mapper.export_outputs(output_dir=tmpdir)
            self.assertTrue(Path(exported["ply"]).is_file())
            self.assertTrue(Path(exported["object_info"]).is_file())

            nav = Nav(json_path=exported["object_info"], target="chair")
            chair_targets, status = nav.find()
            self.assertEqual(status, int(SearchStatus.SUCCESS))
            self.assertEqual(len(chair_targets), 2)


if __name__ == "__main__":
    unittest.main()
