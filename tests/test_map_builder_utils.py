"""建图工具（时间戳二分同步、关键帧判定、掩码腐蚀与 2D 连通域深度过滤）单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from semantic_map.config import ProjectConfig
from semantic_map.mapping.camera_model import CameraIntrinsics, CameraRig
from semantic_map.mapping.map_builder import MapBuilder, TimestampIndex


class TestMapBuilderUtils(unittest.TestCase):
    """验证 MapBuilder 核心辅助算法的正确性。"""

    def test_timestamp_index_bisect_and_max_diff(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            d = Path(tmpdir)
            for ts in (100, 250, 400):
                (d / f"{ts}.jpg").write_bytes(b"fake")
            (d / "ignore_me.txt").write_text("x", encoding="utf-8")

            index = TimestampIndex(str(d))
            self.assertTrue(index.find_closest(240).endswith("250.jpg"))
            self.assertTrue(index.find_closest(90).endswith("100.jpg"))
            self.assertTrue(index.find_closest(500).endswith("400.jpg"))
            # 超过最大容差时返回 None
            self.assertIsNone(index.find_closest(500, max_time_diff=50))
            self.assertIsNotNone(index.find_closest(430, max_time_diff=50))

    def test_is_keyframe_translation_and_rotation(self) -> None:
        pose0 = np.eye(4)
        pose_small = np.eye(4)
        pose_small[0, 3] = 0.05

        self.assertTrue(MapBuilder.is_keyframe(None, pose0, 0.2, 5.0))
        self.assertFalse(MapBuilder.is_keyframe(pose0, pose_small, 0.2, 5.0))

        pose_trans = np.eye(4)
        pose_trans[0, 3] = 0.25
        self.assertTrue(MapBuilder.is_keyframe(pose0, pose_trans, 0.2, 5.0))

        pose_rot = np.eye(4)
        pose_rot[:3, :3] = Rotation.from_euler("z", 10.0, degrees=True).as_matrix()
        self.assertTrue(MapBuilder.is_keyframe(pose0, pose_rot, 0.2, 5.0))

    def test_erode_mask_removes_boundary(self) -> None:
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[5:15, 5:15] = 4
        eroded = MapBuilder.erode_mask(mask, kernel_size=3, iterations=1)
        self.assertEqual(int(eroded[5, 5]), 0)
        self.assertEqual(int(eroded[10, 10]), 4)

    def test_filter_by_mask_components_depth(self) -> None:
        cfg = ProjectConfig()
        intr = CameraIntrinsics(K=np.eye(3), D=np.zeros(4))
        rig = CameraRig(cfg.camera, intr)
        builder = MapBuilder(cfg=cfg, segmenter=None, camera_rig=rig)

        # 构造一个 20x20 掩码，前景类别 4（chair）占据 [2:12, 2:12]
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[2:12, 2:12] = 4

        # 构造 10 个投影落入该连通域的点：前 5 个近点 depth=2.0，后 5 个远背景透射点 depth=10.0
        uv = np.array([[3 + i, 3] for i in range(5)] + [[3 + i, 4] for i in range(5)])
        idxs = np.arange(10)
        depths = np.array([2.0] * 5 + [10.0] * 5, dtype=np.float64)
        points = np.column_stack([np.zeros(10), np.zeros(10), depths])

        lbls, kept_idxs, details = builder.filter_by_mask_components_depth(
            points, uv, idxs, depths, mask, min_cluster_size=5
        )
        # mean_d = 6.0，应仅保留 depth <= 6.0 的前 5 个近点
        self.assertEqual(kept_idxs.tolist(), [0, 1, 2, 3, 4])
        self.assertTrue(np.all(lbls == 4))
        self.assertIn(4, details)
        self.assertAlmostEqual(details[4][0]["avg_depth"], 2.0)


if __name__ == "__main__":
    unittest.main()
