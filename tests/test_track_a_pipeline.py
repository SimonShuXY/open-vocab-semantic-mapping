"""路线 A（离线全局点云深度语义建图与 3D 场景图）端到端及分阶段单元测试。

在无 GPU、无外部数据下载的纯 CPU 环境下完整覆盖：
1. Z-Buffer Splatting 遮挡剔除（验证被前景遮挡的背景点不会透射染色）；
2. 室内虚拟稀疏 LiDAR 采样器（SparseLiDARSimulator）；
3. Stage A1–A5 全流水线在双房间合成场景上的端到端运行：
   - 地面/天花板/墙体分离与 3D Superpoints 过分割；
   - 5 个前景物体节点无粘连精确聚类（AP@50 = 1.0, merge_rate = 0.0）；
   - Top-K 多样性视角归档与 CLIP/DINOv2/Text 向量生成；
   - 双房间切分（office + corridor）与空间关系边提取（on_top_of / next_to / hanging_on）；
   - 四类多模态检索（文本、以图搜物、复杂空间指代、跨房间功能意图）；
4. Stage 断点缓存加载与 `--from-stage stage4_scene_graph` 续跑验证；
5. SceneGraph JSON + NPZ 持久化往返一致性及 v1 ROS2 `objectInfo.json` 兼容性；
6. 3D 实例指标、空间关系 F1 与指代检索评测指标正确性。
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from scripts.eval_offline_scene_graph import evaluate_scene_graph
from scripts.run_offline_pipeline import _build_synthetic_default_config
from semantic_map.datasets.base import FramePacket, SparseLiDARSimulator
from semantic_map.datasets.synthetic import SyntheticIndoorDataset
from semantic_map.eval import compute_3d_instance_metrics, compute_3d_semantic_metrics
from semantic_map.mapping.camera_model import CameraIntrinsics
from semantic_map.offline.pipeline import OfflineSceneGraphPipeline
from semantic_map.offline.schema import SceneGraph
from semantic_map.offline.stage2_visibility import ZBufferVisibilityProjector
from semantic_map.offline.stage5_retriever import (
    MultimodalSceneGraphRetriever,
    parse_spatial_referring_query,
)
from semantic_map.perception.feature_extractor import DeterministicMockFeatureExtractor


class TestTrackAPipeline(unittest.TestCase):
    """路线 A 核心算法与端到端开发流水线测试套件。"""

    def test_zbuffer_splatting_blocks_occluded_background(self) -> None:
        """验证前景稀疏点云通过 Z-Buffer 膨胀可有效阻挡正后方 2m 处的背景墙点。"""
        intr = CameraIntrinsics(
            K=np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 100.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
            orig_width=200,
            orig_height=200,
        )
        frame = FramePacket(
            frame_id=0,
            timestamp=0.0,
            rgb=np.zeros((200, 200, 3), dtype=np.uint8),
            pose_world_sensor=np.eye(4),
            intrinsics=intr,
        )
        # 前景位于 z=2.0，投影在像素 (100, 100)；背景位于 z=5.0，投影在相邻像素 (101, 100)
        pts = np.array(
            [
                [0.0, 0.0, 2.0],      # 前景点 (u=100, v=100)
                [0.025, 0.0, 5.0],    # 背景间隙点 (u=101, v=100)，应被 splat_radius=2 遮挡剔除
                [0.80, 0.0, 5.0],     # 远离前景的可见背景点 (u=132, v=100)，应保留
            ],
            dtype=np.float64,
        )
        projector = ZBufferVisibilityProjector(splat_radius_px=2, depth_tolerance_m=0.08)
        vis = projector.project_visible(pts, frame)
        self.assertEqual(vis.point_indices.tolist(), [0, 2])

    def test_sparse_lidar_simulator_reduces_density(self) -> None:
        """验证室内虚拟稀疏 LiDAR 采样器能按线束大幅稀疏化稠密点云。"""
        rng = np.random.default_rng(7)
        dense_pts = np.column_stack(
            [
                rng.uniform(-1.5, 1.5, size=2000),
                rng.uniform(-0.8, 0.8, size=2000),
                rng.uniform(1.0, 4.0, size=2000),
            ]
        )
        sim = SparseLiDARSimulator(num_rings=16, horiz_res_deg=2.0)
        sparse_pts, _ = sim.sample(dense_pts)
        self.assertGreater(sparse_pts.shape[0], 20)
        self.assertLess(sparse_pts.shape[0], dense_pts.shape[0])

    def test_spatial_query_parser(self) -> None:
        self.assertEqual(
            parse_spatial_referring_query("the monitor on top of the desk"),
            ("the monitor", "on_top_of", "the desk"),
        )
        self.assertEqual(
            parse_spatial_referring_query("the chair next to the desk"),
            ("the chair", "next_to", "the desk"),
        )
        self.assertEqual(
            parse_spatial_referring_query("the red fire box against the wall"),
            ("the red fire box", "wall_attach", None),
        )

    def test_end_to_end_pipeline_resume_and_evaluation(self) -> None:
        """端到端运行合成双房间场景 A1->A5，校验房间、物体、空间关系、四模式检索、续跑与评测指标。"""
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _build_synthetic_default_config(tmpdir)
            pipeline = OfflineSceneGraphPipeline(cfg)
            sg, retriever, summary = pipeline.run()

            self.assertIsNotNone(sg)
            self.assertIsNotNone(retriever)
            # 1) 校验 5 个独立前景物体与 2 个房间被准确重建
            self.assertEqual(len(sg.objects), 5)
            self.assertEqual(len(sg.rooms), 2)
            categories = {o.category for o in sg.objects}
            self.assertEqual(
                categories,
                {"desk", "monitor", "chair", "red fire box", "black cabinet"},
            )

            # 2) 校验关键空间关系边：monitor on_top_of desk, chair next_to desk, red fire box hanging_on wall
            obj_by_cat = {o.category: o for o in sg.objects}
            edge_triples = {(e.subject_id, e.predicate, e.object_id) for e in sg.edges}
            self.assertIn(
                (obj_by_cat["monitor"].node_id, "on_top_of", obj_by_cat["desk"].node_id),
                edge_triples,
            )
            self.assertIn(
                (obj_by_cat["chair"].node_id, "next_to", obj_by_cat["desk"].node_id),
                edge_triples,
            )
            self.assertTrue(
                any(
                    e.subject_id == obj_by_cat["red fire box"].node_id
                    and e.predicate in ("against_wall", "hanging_on")
                    and e.object_id == -1
                    for e in sg.edges
                )
            )
            # 确认 desk 与 red fire box 分属不同房间
            self.assertNotEqual(
                obj_by_cat["desk"].room_id, obj_by_cat["red fire box"].room_id
            )

            # 3) 校验四类多模态检索均准确命中 Top-1
            res_text = retriever.query_text("red fire box", top_k=3)
            self.assertEqual(res_text[0].category, "red fire box")

            # 以图搜物：直接拿 red fire box 归档的紧致裁剪图做查询
            fire_crop_path = obj_by_cat["red fire box"].top_views[0].crop_path
            self.assertIsNotNone(fire_crop_path)
            crop_rgb = cv2.cvtColor(cv2.imread(fire_crop_path), cv2.COLOR_BGR2RGB)
            res_img = retriever.query_image(crop_rgb, top_k=3)
            self.assertEqual(res_img[0].category, "red fire box")

            # 复杂空间指代检索
            res_ref = retriever.query_spatial_referring("the monitor on top of the desk", top_k=3)
            self.assertEqual(res_ref[0].category, "monitor")
            self.assertIn("on_top_of", res_ref[0].reason)

            # 跨房间 + 功能意图检索
            res_room = retriever.query_room_and_affordance(
                room_hint="office", intent_text="sitting near a desk", top_k=3
            )
            self.assertEqual(res_room[0].category, "chair")

            # 4) 校验 SceneGraph 持久化读写往返 + ROS2 兼容 objectInfo.json
            sg_reloaded = SceneGraph.load(tmpdir)
            self.assertEqual(len(sg_reloaded.objects), 5)
            self.assertEqual(len(sg_reloaded.rooms), 2)
            self.assertIsNotNone(sg_reloaded.objects[0].clip_visual_emb)
            obj_info = json.loads((Path(tmpdir) / "objectInfo.json").read_text(encoding="utf-8"))
            self.assertEqual(len(obj_info), 5)

            # 5) 校验断点续跑（仅从 stage4_scene_graph 续跑至 stage5_retrieval，跳过 A1–A3）
            pipeline_resume = OfflineSceneGraphPipeline(cfg)
            sg2, ret2, sum2 = pipeline_resume.run(
                from_stage="stage4_scene_graph", to_stage="stage5_retrieval"
            )
            self.assertNotIn("stage1_geometry", sum2["timings_sec"])
            self.assertNotIn("stage2_visibility", sum2["timings_sec"])
            self.assertIn("stage4_scene_graph", sum2["timings_sec"])
            self.assertEqual(len(sg2.objects), 5)
            self.assertEqual(
                ret2.query_spatial_referring("the chair next to the desk", top_k=1)[0].category,
                "chair",
            )

            # 6) 校验统一量化评测套件在合成场景上的精确分数
            eval_report = evaluate_scene_graph(
                tmpdir, cfg["dataset"], feature_extractor=DeterministicMockFeatureExtractor()
            )
            self.assertAlmostEqual(eval_report["instance_3d"]["AP@50"], 1.0)
            self.assertAlmostEqual(eval_report["instance_3d"]["merge_rate"], 0.0)
            self.assertAlmostEqual(eval_report["instance_3d"]["split_rate"], 0.0)
            self.assertAlmostEqual(eval_report["referring_retrieval"]["Recall@1"], 1.0)

    def test_3d_semantic_and_merge_split_metrics(self) -> None:
        """验证粘连率（merge_rate）与分裂率（split_rate）评测公式准确。"""
        gt_sem = np.array([0, 1, 1, 2, 2, 2], dtype=np.int32)
        pred_sem = np.array([0, 1, 2, 2, 2, 2], dtype=np.int32)
        sem_res = compute_3d_semantic_metrics(pred_sem, gt_sem, ignore_label=0)
        self.assertGreater(sem_res["mIoU"], 0.5)

        # GT 有 2 个实例 (1 和 2)，预测把它们粘连成同一个实例 10 -> merge_rate 应为 1.0
        gt_inst = np.array([1, 1, 1, 2, 2, 2], dtype=np.int32)
        pred_merged = np.array([10, 10, 10, 10, 10, 10], dtype=np.int32)
        m_res = compute_3d_instance_metrics(pred_merged, gt_inst)
        self.assertAlmostEqual(m_res["merge_rate"], 1.0)
        self.assertAlmostEqual(m_res["split_rate"], 0.0)


if __name__ == "__main__":
    unittest.main()
