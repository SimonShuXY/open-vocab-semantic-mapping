"""Replica 室内数据集适配器（兼容 ConceptGraphs / HOV-SG / Nice-SLAM 目录）。"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Optional

import cv2
import numpy as np

from semantic_map.datasets.base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
    depth_to_local_points,
)
from semantic_map.mapping.camera_model import CameraIntrinsics


class ReplicaAdapter(BaseDatasetAdapter):
    """Replica 单场景数据集适配器。"""

    def __init__(
        self,
        scene_dir: str,
        scene_id: Optional[str] = None,
        frame_stride: int = 10,
        max_frames: Optional[int] = None,
        point_stride: int = 4,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        super().__init__(scene_id=scene_id or self.scene_dir.name)
        self.frame_stride = max(1, int(frame_stride))
        self.max_frames = max_frames
        self.point_stride = point_stride

    def _load_cam_params(self) -> tuple[CameraIntrinsics, float]:
        for cand in (
            self.scene_dir / "cam_params.json",
            self.scene_dir.parent / "cam_params.json",
        ):
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                cam = data.get("camera", data)
                K = np.array(
                    [
                        [cam["fx"], 0.0, cam["cx"]],
                        [0.0, cam["fy"], cam["cy"]],
                        [0.0, 0.0, 1.0],
                    ],
                    dtype=np.float64,
                )
                return (
                    CameraIntrinsics(
                        K=K,
                        D=np.zeros(4, dtype=np.float64),
                        orig_width=int(cam["w"]),
                        orig_height=int(cam["h"]),
                    ),
                    float(cam.get("scale", 6553.5)),
                )

        K_default = np.array(
            [[600.0, 0.0, 599.5], [0.0, 600.0, 339.5], [0.0, 0.0, 1.0]],
            dtype=np.float64,
        )
        return CameraIntrinsics(K=K_default, D=np.zeros(4), orig_width=1200, orig_height=680), 6553.5

    def load_global_scene(self) -> GlobalScenePacket:
        import open3d as o3d

        candidates = [
            self.scene_dir / f"{self.scene_id}_mesh.ply",
            self.scene_dir.parent / f"{self.scene_id}_mesh.ply",
            self.scene_dir / "mesh.ply",
        ]
        mesh_path = next((p for p in candidates if p.is_file()), None)
        if mesh_path is None:
            raise FileNotFoundError(f"未找到 Replica 全局网格 .ply 文件: {self.scene_dir}")

        mesh = o3d.io.read_triangle_mesh(str(mesh_path))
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

    def iter_frames(self) -> Iterator[FramePacket]:
        results_dir = self.scene_dir / "results"
        traj_path = self.scene_dir / "traj.txt"
        if not results_dir.is_dir() or not traj_path.is_file():
            raise FileNotFoundError(f"Replica 目录缺少 results/ 或 traj.txt: {self.scene_dir}")

        intr, depth_scale = self._load_cam_params()
        pose_lines = [
            ln.strip()
            for ln in traj_path.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        rgb_files = sorted(results_dir.glob("frame*.jpg"))

        yielded = 0
        for idx, rgb_path in enumerate(rgb_files):
            if idx % self.frame_stride != 0 or idx >= len(pose_lines):
                continue
            if self.max_frames is not None and yielded >= self.max_frames:
                break

            pose = np.fromstring(pose_lines[idx], sep=" ", dtype=np.float64).reshape(4, 4)
            bgr = cv2.imread(str(rgb_path))
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

            depth_name = rgb_path.name.replace("frame", "depth").replace(".jpg", ".png")
            depth_path = results_dir / depth_name
            depth_m = None
            local_pts = None
            local_cols = None
            if depth_path.is_file():
                raw_d = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
                if raw_d is not None:
                    depth_m = raw_d.astype(np.float32) / depth_scale
                    local_pts, local_cols = depth_to_local_points(
                        depth_m, intr.K, rgb=rgb, stride=self.point_stride
                    )

            yield FramePacket(
                frame_id=idx,
                timestamp=float(idx) / 30.0,
                rgb=rgb,
                pose_world_sensor=pose,
                intrinsics=intr,
                local_points=local_pts,
                local_colors=local_cols,
                depth_map=depth_m,
            )
            yielded += 1
