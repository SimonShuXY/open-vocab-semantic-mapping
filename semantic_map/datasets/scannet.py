"""ScanNet v2 公开数据集流式在线适配器。

预期目录结构（标准 ScanNet 解压格式，如 `scene0000_00/`）：
    scene0000_00/
    ├── color/0.jpg, 1.jpg, ...
    ├── depth/0.png, 1.png, ...
    ├── pose/0.txt, 1.txt, ...
    ├── intrinsic/intrinsic_color.txt
    ├── intrinsic/intrinsic_depth.txt
    └── scene0000_00_vh_clean_2.labels.ply   # 可选，仅评测期 load_eval_ground_truth 使用
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from semantic_map.datasets.base import (
    EvaluationGroundTruth,
    FramePacket,
    OnlineDatasetAdapter,
    SparseLiDARSimulator,
    depth_to_local_pointcloud,
)
from semantic_map.mapping.camera_model import CameraIntrinsics, load_pinhole_intrinsics


class ScanNetOnlineAdapter(OnlineDatasetAdapter):
    """严格流式输出 ScanNet 单帧 RGB + 单帧深度反投影点云的适配器。"""

    def __init__(
        self,
        scene_dir: str,
        depth_scale: float = 1000.0,
        pixel_stride: int = 2,
        sparse_simulator: Optional[SparseLiDARSimulator] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        self.color_dir = self.scene_dir / "color"
        self.depth_dir = self.scene_dir / "depth"
        self.pose_dir = self.scene_dir / "pose"
        self.depth_scale = float(depth_scale)
        self.pixel_stride = int(pixel_stride)
        self.sparse_simulator = sparse_simulator

        if not self.color_dir.is_dir() or not self.depth_dir.is_dir():
            raise FileNotFoundError(
                f"ScanNet 场景目录缺少 color/ 或 depth/ 子目录: {self.scene_dir}"
            )

        intr_color_path = self.scene_dir / "intrinsic" / "intrinsic_color.txt"
        intr_depth_path = self.scene_dir / "intrinsic" / "intrinsic_depth.txt"
        self.color_intr: CameraIntrinsics = load_pinhole_intrinsics(str(intr_color_path))
        self.depth_intr: CameraIntrinsics = (
            load_pinhole_intrinsics(str(intr_depth_path))
            if intr_depth_path.is_file()
            else self.color_intr
        )

        # 按帧号数字升序收集所有同时存在 color/depth/pose 的有效帧 ID
        color_ids = {
            int(Path(f).stem)
            for f in os.listdir(self.color_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png")) and Path(f).stem.isdigit()
        }
        depth_ids = {
            int(Path(f).stem)
            for f in os.listdir(self.depth_dir)
            if f.lower().endswith(".png") and Path(f).stem.isdigit()
        }
        pose_ids = {
            int(Path(f).stem)
            for f in os.listdir(self.pose_dir)
            if f.lower().endswith(".txt") and Path(f).stem.isdigit()
        }
        self.frame_ids: List[int] = sorted(color_ids & depth_ids & pose_ids)

    def __len__(self) -> int:
        return len(self.frame_ids)

    def _find_color_file(self, fid: int) -> Path:
        for ext in (".jpg", ".png", ".jpeg"):
            cand = self.color_dir / f"{fid}{ext}"
            if cand.is_file():
                return cand
        raise FileNotFoundError(f"未找到帧 {fid} 对应的彩色图像")

    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        yielded = 0
        for fid in self.frame_ids[:: max(1, frame_stride)]:
            if max_frames is not None and yielded >= max_frames:
                break

            pose = np.loadtxt(str(self.pose_dir / f"{fid}.txt"), dtype=np.float64)
            if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                continue

            rgb_bgr = cv2.imread(str(self._find_color_file(fid)), cv2.IMREAD_COLOR)
            depth_raw = cv2.imread(
                str(self.depth_dir / f"{fid}.png"), cv2.IMREAD_UNCHANGED
            )
            if rgb_bgr is None or depth_raw is None:
                continue

            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            depth_m = depth_raw.astype(np.float32) / self.depth_scale

            # 将 RGB 缩放到与深度图一致分辨率，确保逐像素反投影与掩码对齐精确
            dh, dw = depth_m.shape[:2]
            if rgb.shape[:2] != (dh, dw):
                rgb_aligned = cv2.resize(rgb, (dw, dh), interpolation=cv2.INTER_LINEAR)
            else:
                rgb_aligned = rgb

            local_pts, local_cols = depth_to_local_pointcloud(
                depth_m,
                self.depth_intr.K,
                rgb=rgb_aligned,
                pixel_stride=self.pixel_stride,
            )
            if self.sparse_simulator is not None:
                local_pts, local_cols = self.sparse_simulator.sample(
                    local_pts, local_cols
                )

            yield FramePacket(
                frame_id=fid,
                timestamp=float(fid) / 30.0,
                rgb=rgb_aligned,
                local_points=local_pts,
                local_colors=local_cols,
                depth=depth_m,
                pose_world_sensor=pose,
                intrinsics=self.depth_intr,
                extrinsic_sensor_cam=None,
                side="left",
            )
            yielded += 1

    def load_eval_ground_truth(self) -> Optional[EvaluationGroundTruth]:
        """加载 ScanNet 真值语义标注 PLY（仅在评测阶段按需读取）。"""
        label_plys = sorted(self.scene_dir.glob("*_vh_clean_2.labels.ply"))
        if not label_plys:
            return None
        from plyfile import PlyData

        ply = PlyData.read(str(label_plys[0]))
        v = ply["vertex"].data
        pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        sem = (
            v["label"].astype(np.int32)
            if "label" in v.dtype.names
            else np.zeros(pts.shape[0], dtype=np.int32)
        )
        inst = np.zeros(pts.shape[0], dtype=np.int32)
        return EvaluationGroundTruth(
            gt_points=pts, gt_semantic_labels=sem, gt_instance_labels=inst
        )
