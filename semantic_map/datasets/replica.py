"""Replica 室内高保真数据集流式在线适配器（兼容 NICE-SLAM / ConceptGraphs 目录规范）。

预期目录结构：
    room0/
    ├── results/frame000000.jpg, depth000000.png, ...
    ├── traj.txt            # 每行 16 个浮点数表示 4x4 T_{world <- cam}
    └── cam_params.json     # 包含 camera.{fx, fy, cx, cy, scale, w, h}
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from semantic_map.datasets.base import (
    FramePacket,
    OnlineDatasetAdapter,
    SparseLiDARSimulator,
    depth_to_local_pointcloud,
)
from semantic_map.mapping.camera_model import CameraIntrinsics


class ReplicaOnlineAdapter(OnlineDatasetAdapter):
    """Replica RGB-D 序列流式适配器。"""

    def __init__(
        self,
        scene_dir: str,
        depth_scale: float = 6553.5,
        pixel_stride: int = 2,
        sparse_simulator: Optional[SparseLiDARSimulator] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        self.results_dir = self.scene_dir / "results"
        self.pixel_stride = int(pixel_stride)
        self.sparse_simulator = sparse_simulator

        if not self.results_dir.is_dir():
            raise FileNotFoundError(f"Replica 目录缺少 results/ 子目录: {self.scene_dir}")

        # 加载相机内参与深度比例因子（默认 Replica 600.0 焦距, 6553.5 深度缩放）
        cam_json = self.scene_dir / "cam_params.json"
        if not cam_json.is_file():
            cam_json = self.scene_dir.parent / "cam_params.json"
        if cam_json.is_file():
            meta = json.loads(cam_json.read_text(encoding="utf-8"))
            c = meta.get("camera", meta)
            fx, fy, cx, cy = float(c["fx"]), float(c["fy"]), float(c["cx"]), float(c["cy"])
            self.depth_scale = float(c.get("scale", depth_scale))
            w_ori, h_ori = int(c.get("w", 1200)), int(c.get("h", 680))
        else:
            fx, fy, cx, cy = 600.0, 600.0, 599.5, 339.5
            self.depth_scale = float(depth_scale)
            w_ori, h_ori = 1200, 680

        K = np.array([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=np.float64)
        self.intrinsics = CameraIntrinsics(
            K=K, D=np.zeros(4, dtype=np.float64), orig_width=w_ori, orig_height=h_ori
        )

        # 读取轨迹文件 traj.txt
        traj_path = self.scene_dir / "traj.txt"
        raw_poses = np.loadtxt(str(traj_path), dtype=np.float64)
        self.poses: List[np.ndarray] = [row.reshape(4, 4) for row in raw_poses]
        self.rgb_files: List[Path] = sorted(self.results_dir.glob("frame*.jpg"))
        self.depth_files: List[Path] = sorted(self.results_dir.glob("depth*.png"))
        self.n_frames = min(len(self.poses), len(self.rgb_files), len(self.depth_files))

    def __len__(self) -> int:
        return self.n_frames

    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        yielded = 0
        for idx in range(0, self.n_frames, max(1, frame_stride)):
            if max_frames is not None and yielded >= max_frames:
                break

            rgb_bgr = cv2.imread(str(self.rgb_files[idx]), cv2.IMREAD_COLOR)
            depth_raw = cv2.imread(str(self.depth_files[idx]), cv2.IMREAD_UNCHANGED)
            if rgb_bgr is None or depth_raw is None:
                continue

            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            depth_m = depth_raw.astype(np.float32) / self.depth_scale
            local_pts, local_cols = depth_to_local_pointcloud(
                depth_m, self.intrinsics.K, rgb=rgb, pixel_stride=self.pixel_stride
            )
            if self.sparse_simulator is not None:
                local_pts, local_cols = self.sparse_simulator.sample(local_pts, local_cols)

            yield FramePacket(
                frame_id=idx,
                timestamp=float(idx) / 30.0,
                rgb=rgb,
                local_points=local_pts,
                local_colors=local_cols,
                depth=depth_m,
                pose_world_sensor=self.poses[idx],
                intrinsics=self.intrinsics,
                extrinsic_sensor_cam=None,
                side="left",
            )
            yielded += 1
