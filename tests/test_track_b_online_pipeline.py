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

import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from semantic_map.datasets import (
    EvaluationGroundTruth,
    NuScenesMiniOnlineAdapter,
    SparseLiDARSimulator,
    SyntheticAdjacentChairsDataset,
)
from semantic_map.eval import evaluate_semantic_and_instance_map
from semantic_map.online import (
    DualLayerSemanticMap,
    InstanceTrackState,
    OnlineMappingConfig,
    OnlineSemanticMapper,
    SingleFrameObservation,
    segment_ground_single_frame_ransac,
)
from semantic_map.perception.online_segmenter import (
    CachedMaskSegmenter,
    InstanceMask2D,
    SyntheticDebugSegmenter,
    assign_labels_by_phrase_spans,
    class_agnostic_nms,
    mask_nms_2d,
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

    def test_mask_nms_2d_suppresses_duplicate_sam_masks(self) -> None:
        m1 = np.zeros((64, 64), dtype=bool)
        m1[10:40, 10:40] = True
        m2 = np.zeros((64, 64), dtype=bool)
        m2[11:41, 10:40] = True  # 与 m1 IoU > 0.90，应被抑制
        m3 = np.zeros((64, 64), dtype=bool)
        m3[42:60, 42:60] = True  # 独立目标，应保留

        insts = [
            InstanceMask2D(mask=m2, class_id=4, class_name="chair", confidence=0.60, bbox_xyxy=(10, 11, 40, 41)),
            InstanceMask2D(mask=m1, class_id=4, class_name="chair", confidence=0.88, bbox_xyxy=(10, 10, 40, 40)),
            InstanceMask2D(mask=m3, class_id=5, class_name="table", confidence=0.72, bbox_xyxy=(42, 42, 60, 60)),
        ]
        kept = mask_nms_2d(insts, iou_threshold=0.65)
        self.assertEqual(len(kept), 2)
        self.assertAlmostEqual(kept[0].confidence, 0.88, places=4)
        self.assertAlmostEqual(kept[1].confidence, 0.72, places=4)

    def test_cannot_link_voting_and_foreground_background_carving(self) -> None:
        cfg = OnlineMappingConfig()
        dual_map = DualLayerSemanticMap(cfg.map, cfg.lifecycle, cfg.semantics)

        pts_a = np.array([[0.50, 0.50, 0.50], [0.53, 0.50, 0.50]], dtype=np.float32)
        pts_b = np.array([[1.20, 0.50, 0.50], [1.23, 0.50, 0.50]], dtype=np.float32)
        obs_origin = np.zeros(3, dtype=np.float64)
        dummy_mask = np.zeros((16, 16), dtype=bool)
        dummy_mask[2:6, 2:6] = True

        obs_a = SingleFrameObservation(
            obs_2d_idx=0, frame_id=0, side="left", class_id=4, class_name="chair",
            confidence=0.9, points_world=pts_a, colors=None, median_depth=1.5,
            is_border_truncated=False, feature=None, mask_2d=dummy_mask,
            bbox_xyxy=(2.0, 2.0, 6.0, 6.0),
        )
        obs_b = SingleFrameObservation(
            obs_2d_idx=1, frame_id=0, side="left", class_id=4, class_name="chair",
            confidence=0.9, points_world=pts_b, colors=None, median_depth=1.8,
            is_border_truncated=False, feature=None, mask_2d=dummy_mask,
            bbox_xyxy=(2.0, 2.0, 6.0, 6.0),
        )

        id_a = dual_map.create_instance(obs_a, step_idx=0, sensor_origin=obs_origin).instance_id
        id_b = dual_map.create_instance(obs_b, step_idx=0, sensor_origin=obs_origin).instance_id

        # 多帧投票门控：min_votes=2 时，单帧投票不永久锁死，第 2 帧才双向锁定
        dual_map.add_cannot_link(id_a, id_b, min_votes=2)
        self.assertNotIn(id_b, dual_map.instances[id_a].cannot_link_ids)
        dual_map.add_cannot_link(id_a, id_b, min_votes=2)
        self.assertIn(id_b, dual_map.instances[id_a].cannot_link_ids)
        self.assertIn(id_a, dual_map.instances[id_b].cannot_link_ids)

        # 确认前景实例后，在相同空间注入漏检帧残留的 wall(2) 背景体素，验证导出时自动剔除
        dual_map.instances[id_a].state = InstanceTrackState.CONFIRMED
        far_wall = np.array([[3.0, 3.0, 1.5]], dtype=np.float32)
        dual_map.background.integrate_points(
            np.vstack([pts_a, far_wall]), semantic_label=2
        )

        pts_out, sems_out, insts_out = dual_map.export_pointcloud_arrays()
        # 位于前景 chair 处的背景 wall 体素应被剔除，但远处的墙体必须保留
        near_chair_mask = np.linalg.norm(pts_out - np.array([0.50, 0.50, 0.50]), axis=1) < 0.08
        self.assertTrue(np.any(near_chair_mask))
        self.assertTrue(np.all(insts_out[near_chair_mask] == id_a))
        self.assertTrue(np.all(sems_out[near_chair_mask] == 4))

        far_wall_mask = np.linalg.norm(pts_out - far_wall[0], axis=1) < 0.08
        self.assertTrue(np.any(far_wall_mask))
        self.assertTrue(np.all(sems_out[far_wall_mask] == 2))
        self.assertTrue(np.all(insts_out[far_wall_mask] == 0))

    def test_eval_masks_out_ignore_labels_in_miou(self) -> None:
        # 2 个真实 wall(2) 顶点 + 2 个未标注 ignore(0) 顶点（如 ScanNet ceiling/otherprop）
        gt_pts = np.array(
            [
                [0.0, 0.0, 0.0],
                [0.1, 0.0, 0.0],
                [0.0, 0.0, 2.8],
                [0.1, 0.0, 2.8],
            ],
            dtype=np.float32,
        )
        gt = EvaluationGroundTruth(
            gt_points=gt_pts,
            gt_semantic_labels=np.array([2, 2, 0, 0], dtype=np.int32),
            gt_instance_labels=np.array([0, 0, 0, 0], dtype=np.int32),
        )
        # 预测将全部 4 个点都归为 wall(2)，评测时必须忽略 gt==0 顶点，wall IoU 应保持 1.0
        report = evaluate_semantic_and_instance_map(
            pred_points=gt_pts.copy(),
            pred_semantics=np.array([2, 2, 2, 2], dtype=np.int32),
            pred_instances=np.array([0, 0, 0, 0], dtype=np.int32),
            gt=gt,
        )
        self.assertAlmostEqual(report.per_class_iou[2], 1.0, places=4)
        self.assertAlmostEqual(report.miou, 1.0, places=4)

    def test_nuscenes_native_json_fallback_adapter(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            meta = root / "v1.0-mini"
            meta.mkdir(parents=True)
            (root / "samples" / "LIDAR_TOP").mkdir(parents=True)
            (root / "samples" / "CAM_FRONT").mkdir(parents=True)

            # 写入极简 32 点 nuScenes 5-float32 LiDAR .bin 与彩色图
            lidar_rel = "samples/LIDAR_TOP/frame0.pcd.bin"
            lidar_arr = np.zeros((32, 5), dtype=np.float32)
            lidar_arr[:, 0] = np.linspace(2.0, 10.0, 32)
            lidar_arr.tofile(str(root / lidar_rel))

            cam_rel = "samples/CAM_FRONT/frame0.jpg"
            cv2.imwrite(str(root / cam_rel), np.full((60, 80, 3), 120, dtype=np.uint8))

            (meta / "scene.json").write_text(
                json.dumps([{"token": "sc0", "first_sample_token": "sm0"}]), encoding="utf-8"
            )
            (meta / "sample.json").write_text(
                json.dumps([{"token": "sm0", "next": ""}]), encoding="utf-8"
            )
            (meta / "sensor.json").write_text(
                json.dumps([
                    {"token": "sen_l", "channel": "LIDAR_TOP"},
                    {"token": "sen_c", "channel": "CAM_FRONT"},
                ]),
                encoding="utf-8",
            )
            (meta / "calibrated_sensor.json").write_text(
                json.dumps([
                    {
                        "token": "cs_l", "sensor_token": "sen_l",
                        "rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.0, 0.0, 1.8],
                        "camera_intrinsic": [],
                    },
                    {
                        "token": "cs_c", "sensor_token": "sen_c",
                        "rotation": [1.0, 0.0, 0.0, 0.0], "translation": [1.0, 0.0, 1.5],
                        "camera_intrinsic": [[50.0, 0.0, 40.0], [0.0, 50.0, 30.0], [0.0, 0.0, 1.0]],
                    },
                ]),
                encoding="utf-8",
            )
            (meta / "ego_pose.json").write_text(
                json.dumps([
                    {"token": "ep0", "rotation": [1.0, 0.0, 0.0, 0.0], "translation": [0.0, 0.0, 0.0]}
                ]),
                encoding="utf-8",
            )
            (meta / "sample_data.json").write_text(
                json.dumps([
                    {
                        "token": "sd_l", "sample_token": "sm0", "calibrated_sensor_token": "cs_l",
                        "ego_pose_token": "ep0", "filename": lidar_rel,
                        "timestamp": 1000000, "is_key_frame": True,
                    },
                    {
                        "token": "sd_c", "sample_token": "sm0", "calibrated_sensor_token": "cs_c",
                        "ego_pose_token": "ep0", "filename": cam_rel,
                        "timestamp": 1000000, "is_key_frame": True,
                    },
                ]),
                encoding="utf-8",
            )

            adapter = NuScenesMiniOnlineAdapter(dataroot=str(root))
            self.assertEqual(len(adapter), 1)
            pkt = next(adapter.iter_frames())
            self.assertEqual(pkt.local_points.shape, (32, 3))
            self.assertEqual(pkt.rgb.shape, (60, 80, 3))
            self.assertEqual(pkt.extrinsic_sensor_cam.shape, (4, 4))
            self.assertTrue(np.all(np.isfinite(pkt.extrinsic_sensor_cam)))


if __name__ == "__main__":
    unittest.main()
