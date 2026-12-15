"""ScanNet v4 `.sens` 二进制解包器、3D 实例 GT 类别对齐及 Colab Notebook 格式单元测试。"""

from __future__ import annotations

import json
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

import cv2
import numpy as np

from semantic_map.datasets.scannet import ScanNetOnlineAdapter
from tools.unpack_scannet_sens import (
    COMPRESSION_TYPE_COLOR_JPEG,
    COMPRESSION_TYPE_DEPTH_ZLIB_USHORT,
    unpack_scannet_sens,
)


def _write_mock_scannet_sens_v4(
    sens_path: Path, num_frames: int = 5, width: int = 40, height: int = 30
) -> None:
    """构造严格符合 ScanNet SensorData v4 二进制规范的测试 `.sens` 文件。"""
    intr_color = np.eye(4, dtype=np.float32)
    intr_color[0, 0] = 50.0
    intr_color[1, 1] = 50.0
    intr_color[0, 2] = width * 0.5
    intr_color[1, 2] = height * 0.5
    intr_depth = intr_color.copy()
    extr = np.eye(4, dtype=np.float32)

    sensor_name = b"mock_structure_sensor"
    with open(sens_path, "wb") as f:
        f.write(struct.pack("<I", 4))  # version = 4
        f.write(struct.pack("<Q", len(sensor_name)))
        f.write(sensor_name)
        f.write(intr_color.tobytes())
        f.write(extr.tobytes())
        f.write(intr_depth.tobytes())
        f.write(extr.tobytes())
        f.write(struct.pack("<i", COMPRESSION_TYPE_COLOR_JPEG))
        f.write(struct.pack("<i", COMPRESSION_TYPE_DEPTH_ZLIB_USHORT))
        f.write(struct.pack("<II", width, height))
        f.write(struct.pack("<II", width, height))
        f.write(struct.pack("<f", 1000.0))
        f.write(struct.pack("<Q", num_frames))

        for i in range(num_frames):
            pose = np.eye(4, dtype=np.float32)
            pose[0, 3] = float(i) * 0.2
            # 故意在第 4 帧注入 NaN 位姿，测试坏帧过滤逻辑
            if i == 4:
                pose[0, 3] = np.nan

            rgb_bgr = np.full((height, width, 3), (30 + i * 20, 100, 180), dtype=np.uint8)
            ok, jpg_buf = cv2.imencode(".jpg", rgb_bgr)
            assert ok
            color_bytes = jpg_buf.tobytes()

            depth_u16 = np.full((height, width), 1500 + i * 100, dtype=np.uint16)
            depth_bytes = zlib.compress(depth_u16.tobytes())

            f.write(pose.tobytes())
            f.write(struct.pack("<QQQQ", i * 33, i * 33, len(color_bytes), len(depth_bytes)))
            f.write(color_bytes)
            f.write(depth_bytes)


def _write_mock_scannet_labels_ply(
    ply_path: Path, points: np.ndarray, nyu40_labels: np.ndarray
) -> None:
    """构造二进制小端 ScanNet `*_vh_clean_2.labels.ply` 测试文件。"""
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {points.shape[0]}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property ushort label\n"
        "end_header\n"
    )
    with open(ply_path, "wb") as f:
        f.write(header.encode("ascii"))
        for p, lbl in zip(points, nyu40_labels):
            f.write(struct.pack("<fffH", float(p[0]), float(p[1]), float(p[2]), int(lbl)))


class TestScanNetSensAndGT(unittest.TestCase):
    """验证 `.sens` 解包往返、3D 实例真值对齐与 Colab Notebook 合法性。"""

    def test_unpack_sens_v4_and_scannet_adapter_with_instance_gt(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            scene_dir = root / "scene0000_00"
            scene_dir.mkdir()

            # 1) 写入模拟 .sens 并按 stride=2 抽帧解包（帧 0, 2 有效；帧 4 含 NaN 位姿应自动跳过）
            sens_path = scene_dir / "scene0000_00.sens"
            _write_mock_scannet_sens_v4(sens_path, num_frames=5)
            meta = unpack_scannet_sens(
                str(sens_path), str(scene_dir), frame_stride=2, verbose=False
            )
            self.assertEqual(meta["total_frames"], 5)
            self.assertEqual(meta["exported_frames"], 2)
            self.assertTrue((scene_dir / "intrinsic" / "intrinsic_depth.txt").is_file())

            # 2) 构造 ScanNet TSV + .labels.ply + .segs.json + .aggregation.json
            tsv_path = root / "scannetv2-labels.combined.tsv"
            tsv_path.write_text(
                "id\traw_category\tnyu40id\tnyu40class\n"
                "1\twall\t1\twall\n"
                "2\tfloor\t2\tfloor\n"
                "3\toffice chair\t5\tchair\n"
                "4\tarmchair\t5\tchair\n"
                "5\tcomputer desk\t14\tdesk\n",
                encoding="utf-8",
            )

            # 6 个顶点：0=wall, 1=floor, 2&3=chair实例1(office chair), 4=chair实例2(armchair), 5=desk实例3
            pts = np.arange(18, dtype=np.float32).reshape(6, 3) * 0.1
            nyu_lbls = np.array([1, 2, 5, 5, 5, 14], dtype=np.uint16)
            _write_mock_scannet_labels_ply(
                scene_dir / "scene0000_00_vh_clean_2.labels.ply", pts, nyu_lbls
            )
            (scene_dir / "scene0000_00_vh_clean_2.0.010000.segs.json").write_text(
                json.dumps({"segIndices": [10, 20, 30, 31, 40, 50]}),
                encoding="utf-8",
            )
            (scene_dir / "scene0000_00.aggregation.json").write_text(
                json.dumps(
                    {
                        "segGroups": [
                            {"objectId": 0, "segments": [10], "label": "wall"},
                            {"objectId": 1, "segments": [20], "label": "floor"},
                            {"objectId": 2, "segments": [30, 31], "label": "office chair"},
                            {"objectId": 3, "segments": [40], "label": "armchair"},
                            {"objectId": 4, "segments": [50], "label": "computer desk"},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            # 3) 通过 ScanNetOnlineAdapter 流式读取并验证 3D 实例 GT 与类别空间精确对齐
            adapter = ScanNetOnlineAdapter(str(scene_dir), pixel_stride=2)
            self.assertEqual(len(adapter), 2)
            frames = list(adapter.iter_frames())
            self.assertEqual([f.frame_id for f in frames], [0, 2])
            self.assertGreater(frames[0].local_points.shape[0], 50)
            self.assertAlmostEqual(float(frames[1].pose_world_sensor[0, 3]), 0.4, places=4)

            target_map = {"background": 0, "floor": 1, "wall": 2, "desk": 3, "chair": 4}
            gt = adapter.load_eval_ground_truth(
                target_name_to_value=target_map, background_labels=(0, 1, 2)
            )
            self.assertIsNotNone(gt)
            # 语义标签应精确对齐到 target_map: [wall=2, floor=1, chair=4, chair=4, chair=4, desk=3]
            self.assertEqual(gt.gt_semantic_labels.tolist(), [2, 1, 4, 4, 4, 3])
            # 背景类 wall/floor 实例 ID 必须为 0；两把椅子与书桌应为 3 个独立正整数实例 [1, 1, 2, 3]
            self.assertEqual(gt.gt_instance_labels.tolist(), [0, 0, 1, 1, 2, 3])

    def test_colab_notebook_is_valid_nbformat_json(self) -> None:
        nb_path = (
            Path(__file__).resolve().parent.parent
            / "notebooks"
            / "colab_track_b_pipeline.ipynb"
        )
        self.assertTrue(nb_path.is_file())
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb.get("nbformat"), 4)
        self.assertGreaterEqual(len(nb.get("cells", [])), 8)


if __name__ == "__main__":
    unittest.main()
