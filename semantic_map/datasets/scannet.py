"""ScanNet v2 数据集适配器（兼容 ScanNet200 标签映射与 ScanRefer / Nr3D 检索标注）。"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Iterator, List, Optional

import cv2
import numpy as np

from semantic_map.datasets.base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
    ReferQuerySample,
    depth_to_local_points,
)
from semantic_map.mapping.camera_model import load_pinhole_intrinsics


class ScanNetAdapter(BaseDatasetAdapter):
    """ScanNet v2 单场景数据集适配器。"""

    def __init__(
        self,
        scene_dir: str,
        scene_id: Optional[str] = None,
        frame_stride: int = 10,
        max_frames: Optional[int] = None,
        depth_scale: float = 1000.0,
        point_stride: int = 4,
        refer_annotations_path: Optional[str] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        super().__init__(scene_id=scene_id or self.scene_dir.name)
        self.frame_stride = max(1, int(frame_stride))
        self.max_frames = max_frames
        self.depth_scale = depth_scale
        self.point_stride = point_stride
        self.refer_annotations_path = refer_annotations_path

    def _find_global_ply(self) -> Path:
        candidates = [
            self.scene_dir / f"{self.scene_id}_vh_clean_2.ply",
            self.scene_dir / f"{self.scene_id}_vh_clean.ply",
        ]
        for path in candidates:
            if path.is_file():
                return path
        for p in sorted(self.scene_dir.glob("*.ply")):
            if "labels" not in p.name:
                return p
        raise FileNotFoundError(f"在 {self.scene_dir} 下未找到 ScanNet 全局点云 .ply 文件")

    def load_global_scene(self) -> GlobalScenePacket:
        import open3d as o3d

        ply_path = self._find_global_ply()
        mesh = o3d.io.read_triangle_mesh(str(ply_path))
        if mesh.has_vertices():
            points = np.asarray(mesh.vertices, dtype=np.float64)
            colors = (
                np.asarray(mesh.vertex_colors, dtype=np.float32)
                if mesh.has_vertex_colors()
                else None
            )
            if not mesh.has_vertex_normals():
                mesh.compute_vertex_normals()
            normals = np.asarray(mesh.vertex_normals, dtype=np.float32)
        else:
            pcd = o3d.io.read_point_cloud(str(ply_path))
            points = np.asarray(pcd.points, dtype=np.float64)
            colors = (
                np.asarray(pcd.colors, dtype=np.float32) if pcd.has_colors() else None
            )
            normals = (
                np.asarray(pcd.normals, dtype=np.float32) if pcd.has_normals() else None
            )

        gt_sem = None
        labels_ply = self.scene_dir / f"{self.scene_id}_vh_clean_2.labels.ply"
        if labels_ply.is_file():
            try:
                from plyfile import PlyData

                plydata = PlyData.read(str(labels_ply))
                if "label" in plydata["vertex"].data.dtype.names:
                    gt_sem = plydata["vertex"].data["label"].astype(np.int32)
            except Exception:
                gt_sem = None

        return GlobalScenePacket(
            scene_id=self.scene_id,
            global_points=points,
            global_colors=colors,
            global_normals=normals,
            gt_semantic_labels=gt_sem,
        )

    def iter_frames(self) -> Iterator[FramePacket]:
        color_dir = self.scene_dir / "color"
        depth_dir = self.scene_dir / "depth"
        pose_dir = self.scene_dir / "pose"
        intr_color_path = self.scene_dir / "intrinsic" / "intrinsic_color.txt"
        intr_depth_path = self.scene_dir / "intrinsic" / "intrinsic_depth.txt"

        if not color_dir.is_dir() or not pose_dir.is_dir():
            raise FileNotFoundError(f"ScanNet 场景目录缺少 color/ 或 pose/: {self.scene_dir}")

        intr_color = load_pinhole_intrinsics(str(intr_color_path))
        intr_depth = (
            load_pinhole_intrinsics(str(intr_depth_path))
            if intr_depth_path.is_file()
            else intr_color
        )

        fnames = sorted(
            [f for f in os.listdir(color_dir) if f.endswith((".jpg", ".png"))],
            key=lambda fn: int(os.path.splitext(fn)[0]),
        )

        yielded = 0
        for idx, fn in enumerate(fnames):
            if idx % self.frame_stride != 0:
                continue
            if self.max_frames is not None and yielded >= self.max_frames:
                break

            stem = os.path.splitext(fn)[0]
            frame_id = int(stem)
            pose_path = pose_dir / f"{stem}.txt"
            if not pose_path.is_file():
                continue

            pose = np.loadtxt(str(pose_path), dtype=np.float64)
            if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                continue

            bgr = cv2.imread(str(color_dir / fn))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            depth_m = None
            local_pts = None
            local_cols = None
            depth_path = depth_dir / f"{stem}.png"
            if depth_path.is_file():
                raw_d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if raw_d is not None:
                    depth_m = raw_d.astype(np.float32) / float(self.depth_scale)
                    rgb_aligned = (
                        cv2.resize(rgb, (depth_m.shape[1], depth_m.shape[0]))
                        if rgb.shape[:2] != depth_m.shape[:2]
                        else rgb
                    )
                    local_pts, local_cols = depth_to_local_points(
                        depth_m, intr_depth.K, rgb=rgb_aligned, stride=self.point_stride
                    )

            yield FramePacket(
                frame_id=frame_id,
                timestamp=float(frame_id) / 30.0,
                rgb=rgb,
                pose_world_sensor=pose,
                intrinsics=intr_color,
                local_points=local_pts,
                local_colors=local_cols,
                depth_map=depth_m,
            )
            yielded += 1

    def load_refer_queries(self) -> List[ReferQuerySample]:
        if not self.refer_annotations_path:
            return []
        path = Path(self.refer_annotations_path)
        if not path.is_file():
            return []

        raw = json.loads(path.read_text(encoding="utf-8"))
        samples: List[ReferQuerySample] = []
        for idx, item in enumerate(raw):
            if item.get("scene_id") != self.scene_id:
                continue
            samples.append(
                ReferQuerySample(
                    query_id=str(item.get("ann_id", idx)),
                    scene_id=self.scene_id,
                    text=str(item.get("description") or item.get("utterance", "")),
                    gt_object_id=int(item.get("object_id", -1)),
                    target_class=item.get("object_name"),
                )
            )
        return samples
