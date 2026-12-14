"""Matterport3D (MP3D) 多房间室内数据集适配器（用于路线 A 跨房间层次化场景图验证）。

典型解压后的单房屋目录布局（如 `data/mp3d/<house_id>/`）：
- `house_segmentations/<house_id>.ply` 或 `region_segmentations/region*.ply`（全局与分房间网格）
- `undistorted_color_images/*.jpg`
- `undistorted_depth_images/*.png`（深度单位 1/4000 米）
- `undistorted_camera_parameters/<house_id>.conf`（包含每视角内参与 4x4 位姿）
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import cv2
import numpy as np

from semantic_map.datasets.base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
    depth_to_local_points,
)
from semantic_map.mapping.camera_model import CameraIntrinsics


class Matterport3DAdapter(BaseDatasetAdapter):
    """Matterport3D 单房屋多房间场景适配器。"""

    def __init__(
        self,
        scene_dir: str,
        scene_id: Optional[str] = None,
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        depth_scale: float = 4000.0,
        point_stride: int = 4,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        super().__init__(scene_id=scene_id or self.scene_dir.name)
        self.frame_stride = max(1, int(frame_stride))
        self.max_frames = max_frames
        self.depth_scale = depth_scale
        self.point_stride = point_stride

    def load_global_scene(self) -> GlobalScenePacket:
        """合并 `region_segmentations/region*.ply`（带房间 ID 真值）或读取整屋 PLY。"""
        import open3d as o3d

        region_dir = self.scene_dir / "region_segmentations"
        region_plys = sorted(region_dir.glob("region*.ply")) if region_dir.is_dir() else []

        if region_plys:
            pts_list: List[np.ndarray] = []
            col_list: List[np.ndarray] = []
            nrm_list: List[np.ndarray] = []
            room_list: List[np.ndarray] = []
            for r_idx, r_ply in enumerate(region_plys):
                mesh = o3d.io.read_triangle_mesh(str(r_ply))
                if not mesh.has_vertices():
                    continue
                if not mesh.has_vertex_normals():
                    mesh.compute_vertex_normals()
                verts = np.asarray(mesh.vertices, dtype=np.float64)
                pts_list.append(verts)
                nrm_list.append(np.asarray(mesh.vertex_normals, dtype=np.float32))
                if mesh.has_vertex_colors():
                    col_list.append(np.asarray(mesh.vertex_colors, dtype=np.float32))
                room_list.append(np.full(verts.shape[0], r_idx, dtype=np.int32))

            return GlobalScenePacket(
                scene_id=self.scene_id,
                global_points=np.vstack(pts_list),
                global_colors=np.vstack(col_list) if len(col_list) == len(pts_list) else None,
                global_normals=np.vstack(nrm_list),
                gt_room_labels=np.concatenate(room_list),
            )

        house_ply = self.scene_dir / "house_segmentations" / f"{self.scene_id}.ply"
        if not house_ply.is_file():
            raise FileNotFoundError(
                f"未找到 Matterport3D region_segmentations/ 或 {house_ply}"
            )
        mesh = o3d.io.read_triangle_mesh(str(house_ply))
        if not mesh.has_vertex_normals():
            mesh.compute_vertex_normals()
        return GlobalScenePacket(
            scene_id=self.scene_id,
            global_points=np.asarray(mesh.vertices, dtype=np.float64),
            global_colors=(
                np.asarray(mesh.vertex_colors, dtype=np.float32)
                if mesh.has_vertex_colors()
                else None
            ),
            global_normals=np.asarray(mesh.vertex_normals, dtype=np.float32),
        )

    def _parse_conf(self) -> List[Tuple[str, str, np.ndarray, np.ndarray]]:
        """解析 MP3D `.conf` 文件中的视角文件名、3x3 内参与 4x4 位姿矩阵。"""
        conf_dir = self.scene_dir / "undistorted_camera_parameters"
        conf_files = sorted(conf_dir.glob("*.conf")) if conf_dir.is_dir() else []
        if not conf_files:
            return []

        records: List[Tuple[str, str, np.ndarray, np.ndarray]] = []
        current_K = np.eye(3, dtype=np.float64)
        for line in conf_files[0].read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if not parts:
                continue
            if parts[0] == "intrinsics_matrix" and len(parts) >= 10:
                current_K = np.array([float(v) for v in parts[1:10]], dtype=np.float64).reshape(
                    3, 3
                )
            elif parts[0] == "scan" and len(parts) >= 19:
                depth_name = parts[1]
                color_name = parts[2]
                pose = np.array([float(v) for v in parts[3:19]], dtype=np.float64).reshape(4, 4)
                records.append((color_name, depth_name, current_K.copy(), pose))
        return records

    def iter_frames(self) -> Iterator[FramePacket]:
        """迭代加载 Matterport3D 去畸变多视角 RGB-D 观测帧。"""
        color_dir = self.scene_dir / "undistorted_color_images"
        depth_dir = self.scene_dir / "undistorted_depth_images"
        records = self._parse_conf()

        yielded = 0
        for idx, (color_name, depth_name, K, pose) in enumerate(records):
            if idx % self.frame_stride != 0:
                continue
            if self.max_frames is not None and yielded >= self.max_frames:
                break

            bgr = cv2.imread(str(color_dir / color_name))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            intr = CameraIntrinsics(
                K=K, D=np.zeros(4, dtype=np.float64), orig_width=rgb.shape[1], orig_height=rgb.shape[0]
            )

            depth_m = None
            local_pts = None
            local_cols = None
            depth_path = depth_dir / depth_name
            if depth_path.is_file():
                raw_d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if raw_d is not None:
                    depth_m = raw_d.astype(np.float32) / float(self.depth_scale)
                    local_pts, local_cols = depth_to_local_points(
                        depth_m, K, rgb=rgb, stride=self.point_stride
                    )

            yield FramePacket(
                frame_id=idx,
                timestamp=float(idx),
                rgb=rgb,
                pose_world_sensor=pose,
                intrinsics=intr,
                local_points=local_pts,
                local_colors=local_cols,
                depth_map=depth_m,
                metadata={"color_name": color_name},
            )
            yielded += 1
