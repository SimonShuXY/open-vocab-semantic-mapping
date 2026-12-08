"""相机标定解析、TF 文本解析、鱼眼/针孔投影与 3D 框裁剪绘制单元测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_map.config import CameraConfig, MatrixTransformConfig, QuaternionTransformConfig
from semantic_map.mapping.camera_model import (
    CameraIntrinsics,
    CameraRig,
    load_all_odoms,
    load_fisheye_calibration,
    parse_tf_message_text,
)
from semantic_map.mapping.instance_extractor import (
    clip_segment_near_plane,
    cohen_sutherland_clip,
    project_box_to_image,
)


SAMPLE_TF = (
    "TFMessage(transforms=[geometry_msgs.msg.TransformStamped("
    "header=std_msgs.msg.Header(stamp=builtin_interfaces.msg.Time(sec=1752495308, nanosec=123), "
    "frame_id='odom'), child_frame_id='base_link', "
    "transform=geometry_msgs.msg.Transform("
    "translation=geometry_msgs.msg.Vector3(x=1.5, y=-2.0, z=0.25), "
    "rotation=geometry_msgs.msg.Quaternion(x=0.0, y=0.0, z=0.0, w=1.0)))])"
)


class TestCameraAndBBox(unittest.TestCase):
    """验证几何变换、TF 解析、投影去重及近平面/2D 边界裁剪逻辑。"""

    def test_parse_tf_and_load_all_odoms(self) -> None:
        parsed = parse_tf_message_text(SAMPLE_TF)
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed["frame_id"], "odom")
        self.assertEqual(parsed["child_frame_id"], "base_link")
        self.assertEqual(parsed["translation"], (1.5, -2.0, 0.25))

        with tempfile.TemporaryDirectory() as tmpdir:
            p_dir = Path(tmpdir)
            (p_dir / "200.txt").write_text(SAMPLE_TF, encoding="utf-8")
            # 另一条非 odom->base_link 的记录应被过滤
            other_tf = SAMPLE_TF.replace("frame_id='odom'", "frame_id='map'")
            (p_dir / "100.txt").write_text(other_tf, encoding="utf-8")
            # 兼容 ScanNet 4x4 矩阵格式
            (p_dir / "50.txt").write_text(
                "\n".join([" ".join(map(str, row)) for row in np.eye(4)]),
                encoding="utf-8",
            )

            odoms = load_all_odoms(str(p_dir))
            self.assertEqual([ts for ts, _ in odoms], [50, 200])
            np.testing.assert_allclose(odoms[1][1][:3, 3], [1.5, -2.0, 0.25])

    def test_fisheye_calibration_scaling_and_projection_dedup(self) -> None:
        calib = {
            "cameras": [
                {
                    "width": 1600,
                    "height": 1200,
                    "intrinsic": {"fl_x": 800.0, "fl_y": 800.0, "cx": 800.0, "cy": 600.0},
                    "distortion": {"params": {"k1": 0.0, "k2": 0.0, "k3": 0.0, "k4": 0.0}},
                }
            ]
        }
        with tempfile.TemporaryDirectory() as tmpdir:
            c_path = Path(tmpdir) / "calibration.json"
            c_path.write_text(json.dumps(calib), encoding="utf-8")
            left, right = load_fisheye_calibration(str(c_path))
            self.assertIsNone(right)

            # 自动按图像实际尺寸 400x300 缩放 0.25 倍
            K_auto = left.get_scaled_K(img_size=(300, 400), explicit_scale=None)
            self.assertAlmostEqual(K_auto[0, 0], 200.0)
            self.assertAlmostEqual(K_auto[0, 2], 200.0)
            self.assertAlmostEqual(K_auto[1, 2], 150.0)

        # 使用单位外参验证同像素冲突仅保留最近深度点 + 过滤相机后方点
        cam_cfg = CameraConfig(
            model_type="fisheye",
            intrinsic_scale=0.25,
            base_to_lidar=QuaternionTransformConfig([0, 0, 0, 1], [0, 0, 0], invert=False),
            lidar_to_left_cam=MatrixTransformConfig(
                rotation=np.eye(3).tolist(), translation=[0, 0, 0]
            ),
        )
        rig = CameraRig(cam_cfg, left_intrinsics=left)
        pts_world = np.array(
            [
                [0.0, 0.0, 5.0],   # 同像素远点
                [0.0, 0.0, 2.0],   # 同像素近点（应胜出）
                [0.0, 0.0, -3.0],  # 相机后方点（应丢弃）
            ],
            dtype=np.float64,
        )
        uv, idxs, depths = rig.project_points_to_image(
            pts_world, np.eye(4), img_size=(300, 400), side="left"
        )
        self.assertEqual(idxs.tolist(), [1])
        self.assertAlmostEqual(float(depths[0]), 2.0)
        self.assertEqual(uv[0].tolist(), [200, 150])

    def test_near_plane_and_2d_clip_and_box_draw(self) -> None:
        # 一端在后方 z=-1，一端在前方 z=1，应裁剪到 z=0.05
        res = clip_segment_near_plane(
            np.array([0.0, 0.0, -1.0]), np.array([2.0, 0.0, 1.0]), z_near=0.05
        )
        self.assertIsNotNone(res)
        q1, q2 = res
        self.assertAlmostEqual(float(q1[2]), 0.05)
        self.assertAlmostEqual(float(q2[2]), 1.0)

        # 两端均在后方应返回 None
        self.assertIsNone(
            clip_segment_near_plane(
                np.array([0.0, 0.0, -2.0]), np.array([1.0, 1.0, -0.5]), z_near=0.05
            )
        )

        # Cohen-Sutherland 2D 裁剪
        clipped = cohen_sutherland_clip((-50.0, 50.0), (150.0, 50.0), width=100, height=100)
        self.assertEqual(clipped, ((0.0, 50.0), (100.0, 50.0)))

        # 端到端绘制包围盒（包含部分顶点在相机后方的极端情形）
        intr = CameraIntrinsics(
            K=np.array([[200.0, 0.0, 100.0], [0.0, 200.0, 100.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4),
        )
        cam_cfg = CameraConfig(
            model_type="pinhole",
            intrinsic_scale=1.0,
            base_to_lidar=QuaternionTransformConfig([0, 0, 0, 1], [0, 0, 0], invert=False),
            lidar_to_left_cam=MatrixTransformConfig(np.eye(3).tolist(), [0, 0, 0]),
        )
        rig = CameraRig(cam_cfg, intr)
        corners = np.array(
            [
                [-0.5, -0.5, -0.5],
                [0.5, -0.5, -0.5],
                [0.5, 0.5, -0.5],
                [-0.5, 0.5, -0.5],
                [-0.5, -0.5, 2.0],
                [0.5, -0.5, 2.0],
                [0.5, 0.5, 2.0],
                [-0.5, 0.5, 2.0],
            ],
            dtype=np.float64,
        )
        canvas = np.zeros((200, 200, 3), dtype=np.uint8)
        drawn = project_box_to_image(corners, np.eye(4), canvas, rig, side="left")
        # 应成功绘制了绿色线框像素且不抛出异常
        self.assertGreater(int(np.count_nonzero(drawn[:, :, 1])), 0)


if __name__ == "__main__":
    unittest.main()
