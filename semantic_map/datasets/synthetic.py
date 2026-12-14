"""内置双房间多物体合成室内场景数据集（零外部数据下载一键跑通全链路 CI）。

场景设计（真实物理米制坐标，总尺寸 8m × 4m × 2.8m）：
- **房间 0（Office，x ∈ [0, 4.0]）**：
  - 地面（z = 0.0）、天花板（z = 2.8）、四周墙体（在 x = 4.0 处留 1.0m 宽门洞 y ∈ [1.5, 2.5]）；
  - `desk`（实例 1）：木色办公桌，中心 (1.5, 2.0, 0.4)，高 0.8m；
  - `monitor`（实例 2）：黑色显示器，放置于 `desk` 顶面（z ∈ [0.80, 1.30]），满足 `on_top_of`；
  - `chair`（实例 3）：蓝色办公椅，位于 `desk` 旁 (2.25, 2.0, 0.45)，满足 `next_to`；
- **房间 1（Corridor，x ∈ [4.0, 8.0]）**：
  - `red fire box`（实例 4）：红色灭火器箱，紧贴北墙 y ≈ 3.88，满足 `against_wall`；
  - `black cabinet`（实例 5）：深灰储物柜，位于 (6.5, 1.2, 0.6)。

该合成场景同时产出精准的 `GlobalScenePacket`（含语义/实例/房间/关系真值）、多角度
渲染 RGB 帧（带精确深度与 2D 实例真值元数据）以及复杂空间指代查询测试集，供离线
单元测试与开发阶段快速验证路线 A 全部 5 个阶段。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterator, List, Tuple

import numpy as np

from semantic_map.datasets.base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
    ReferQuerySample,
)
from semantic_map.mapping.camera_model import CameraIntrinsics


@dataclass
class _SyntheticObjectSpec:
    inst_id: int
    sem_id: int
    label: str
    room_id: int
    min_xyz: Tuple[float, float, float]
    max_xyz: Tuple[float, float, float]
    rgb_u8: Tuple[int, int, int]


def _sample_plane_grid(
    u_range: Tuple[float, float],
    v_range: Tuple[float, float],
    fixed_val: float,
    axis: int,
    step: float = 0.08,
) -> np.ndarray:
    """在指定坐标轴上生成均匀平面网格点云。"""
    us = np.arange(u_range[0], u_range[1] + 1e-6, step)
    vs = np.arange(v_range[0], v_range[1] + 1e-6, step)
    gu, gv = np.meshgrid(us, vs)
    u_flat, v_flat = gu.ravel(), gv.ravel()
    w_flat = np.full_like(u_flat, fixed_val)
    if axis == 2:
        return np.stack([u_flat, v_flat, w_flat], axis=-1)
    if axis == 1:
        return np.stack([u_flat, w_flat, v_flat], axis=-1)
    return np.stack([w_flat, u_flat, v_flat], axis=-1)


def _sample_box_surface(
    min_xyz: Tuple[float, float, float],
    max_xyz: Tuple[float, float, float],
    step: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray]:
    """在 3D 轴对齐长方体 6 个外表面采样点云及其外法向量。"""
    x0, y0, z0 = min_xyz
    x1, y1, z1 = max_xyz
    faces = [
        (_sample_plane_grid((x0, x1), (y0, y1), z1, axis=2, step=step), [0, 0, 1]),
        (_sample_plane_grid((x0, x1), (y0, y1), z0, axis=2, step=step), [0, 0, -1]),
        (_sample_plane_grid((x0, x1), (z0, z1), y1, axis=1, step=step), [0, 1, 0]),
        (_sample_plane_grid((x0, x1), (z0, z1), y0, axis=1, step=step), [0, -1, 0]),
        (_sample_plane_grid((y0, y1), (z0, z1), x1, axis=0, step=step), [1, 0, 0]),
        (_sample_plane_grid((y0, y1), (z0, z1), x0, axis=0, step=step), [-1, 0, 0]),
    ]
    pts = np.vstack([f[0] for f in faces])
    nrms = np.vstack([np.tile(np.array(f[1], dtype=np.float32), (f[0].shape[0], 1)) for f in faces])
    return pts, nrms


def _look_at_pose(cam_pos: np.ndarray, target_pos: np.ndarray) -> np.ndarray:
    """构造 OpenCV 相机系（+Z 朝向目标，+X 向右，+Y 向下）的 `T_{world <- cam}` 位姿。"""
    forward = target_pos - cam_pos
    forward = forward / np.linalg.norm(forward)
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    right /= np.linalg.norm(right)
    down = np.cross(forward, right)

    T = np.eye(4, dtype=np.float64)
    T[:3, 0] = right
    T[:3, 1] = down
    T[:3, 2] = forward
    T[:3, 3] = cam_pos
    return T


class SyntheticIndoorDataset(BaseDatasetAdapter):
    """内置双房间多物体合成数据集（无需任何外部文件，支持端到端 CI 与调试）。"""

    LABEL_ID_TO_NAME: Dict[int, str] = {
        0: "background",
        1: "floor",
        2: "wall",
        3: "ceiling",
        4: "desk",
        5: "monitor",
        6: "chair",
        7: "red fire box",
        8: "black cabinet",
    }

    def __init__(self, scene_id: str = "synthetic_two_room_01") -> None:
        super().__init__(scene_id=scene_id)
        self.img_w = 320
        self.img_h = 240
        self.intrinsics = CameraIntrinsics(
            K=np.array([[220.0, 0.0, 160.0], [0.0, 220.0, 120.0], [0.0, 0.0, 1.0]]),
            D=np.zeros(4, dtype=np.float64),
            orig_width=self.img_w,
            orig_height=self.img_h,
        )
        self.objects: List[_SyntheticObjectSpec] = [
            _SyntheticObjectSpec(
                inst_id=1,
                sem_id=4,
                label="desk",
                room_id=0,
                min_xyz=(1.0, 1.5, 0.05),
                max_xyz=(2.0, 2.5, 0.80),
                rgb_u8=(165, 115, 65),
            ),
            _SyntheticObjectSpec(
                inst_id=2,
                sem_id=5,
                label="monitor",
                room_id=0,
                min_xyz=(1.30, 1.75, 0.82),
                max_xyz=(1.65, 2.25, 1.32),
                rgb_u8=(30, 35, 45),
            ),
            _SyntheticObjectSpec(
                inst_id=3,
                sem_id=6,
                label="chair",
                room_id=0,
                min_xyz=(2.20, 1.75, 0.05),
                max_xyz=(2.75, 2.25, 0.95),
                rgb_u8=(45, 95, 195),
            ),
            _SyntheticObjectSpec(
                inst_id=4,
                sem_id=7,
                label="red fire box",
                room_id=1,
                min_xyz=(5.40, 3.62, 0.90),
                max_xyz=(5.85, 3.92, 1.55),
                rgb_u8=(215, 35, 35),
            ),
            _SyntheticObjectSpec(
                inst_id=5,
                sem_id=8,
                label="black cabinet",
                room_id=1,
                min_xyz=(6.10, 0.50, 0.05),
                max_xyz=(7.00, 1.20, 1.25),
                rgb_u8=(40, 42, 46),
            ),
        ]
        self._global_cache: GlobalScenePacket | None = None

    def load_global_scene(self) -> GlobalScenePacket:
        """构建带精确语义/实例/房间/关系真值的双房间三维全局点云。"""
        if self._global_cache is not None:
            return self._global_cache

        pts_parts: List[np.ndarray] = []
        col_parts: List[np.ndarray] = []
        nrm_parts: List[np.ndarray] = []
        sem_parts: List[np.ndarray] = []
        inst_parts: List[np.ndarray] = []
        room_parts: List[np.ndarray] = []

        def _append(pts, nrm, rgb_u8, sem_id, inst_id):
            n = pts.shape[0]
            pts_parts.append(pts)
            nrm_parts.append(nrm.astype(np.float32))
            col_parts.append(
                np.tile(np.array(rgb_u8, dtype=np.float32) / 255.0, (n, 1))
            )
            sem_parts.append(np.full(n, sem_id, dtype=np.int32))
            inst_parts.append(np.full(n, inst_id, dtype=np.int32))
            rooms = np.where(pts[:, 0] < 4.0, 0, 1).astype(np.int32)
            room_parts.append(rooms)

        # 1) 地面 (z = 0.0) 与天花板 (z = 2.8)
        floor_pts = _sample_plane_grid((0.0, 8.0), (0.0, 4.0), 0.0, axis=2, step=0.10)
        _append(floor_pts, np.tile([0, 0, 1], (len(floor_pts), 1)), (185, 185, 180), 1, 0)

        ceil_pts = _sample_plane_grid((0.0, 8.0), (0.0, 4.0), 2.8, axis=2, step=0.14)
        _append(ceil_pts, np.tile([0, 0, -1], (len(ceil_pts), 1)), (235, 235, 235), 3, 0)

        # 2) 外围四面墙 + 中间带门洞（y ∈ [1.5, 2.5]）的隔墙 (x = 4.0)
        wall_specs = [
            (_sample_plane_grid((0.0, 8.0), (0.0, 2.8), 0.0, axis=1, step=0.12), [0, 1, 0]),
            (_sample_plane_grid((0.0, 8.0), (0.0, 2.8), 4.0, axis=1, step=0.12), [0, -1, 0]),
            (_sample_plane_grid((0.0, 4.0), (0.0, 2.8), 0.0, axis=0, step=0.12), [1, 0, 0]),
            (_sample_plane_grid((0.0, 4.0), (0.0, 2.8), 8.0, axis=0, step=0.12), [-1, 0, 0]),
            (_sample_plane_grid((0.0, 1.45), (0.0, 2.8), 4.0, axis=0, step=0.12), [1, 0, 0]),
            (_sample_plane_grid((2.55, 4.0), (0.0, 2.8), 4.0, axis=0, step=0.12), [1, 0, 0]),
        ]
        for w_pts, w_nrm in wall_specs:
            _append(w_pts, np.tile(w_nrm, (len(w_pts), 1)), (220, 220, 215), 2, 0)

        # 3) 5 个前景目标物体表面点云
        for obj in self.objects:
            o_pts, o_nrms = _sample_box_surface(obj.min_xyz, obj.max_xyz, step=0.05)
            _append(o_pts, o_nrms, obj.rgb_u8, obj.sem_id, obj.inst_id)

        gt_relations = [
            {"subject_id": 2, "predicate": "on_top_of", "object_id": 1},
            {"subject_id": 3, "predicate": "next_to", "object_id": 1},
            {"subject_id": 4, "predicate": "against_wall", "object_id": -1},
        ]

        self._global_cache = GlobalScenePacket(
            scene_id=self.scene_id,
            global_points=np.vstack(pts_parts),
            global_colors=np.vstack(col_parts),
            global_normals=np.vstack(nrm_parts),
            gt_semantic_labels=np.concatenate(sem_parts),
            gt_instance_labels=np.concatenate(inst_parts),
            gt_room_labels=np.concatenate(room_parts),
            label_id_to_name=dict(self.LABEL_ID_TO_NAME),
            gt_relations=gt_relations,
        )
        return self._global_cache

    def _render_frame(
        self, frame_id: int, pose: np.ndarray, scene: GlobalScenePacket
    ) -> FramePacket:
        """通过轻量级 Z-Buffer 投影将全局场景渲染为 RGB、深度图与 2D 真值实例掩码。"""
        h, w = self.img_h, self.img_w
        K = self.intrinsics.K
        T_cw = np.linalg.inv(pose)
        pts_cam = scene.global_points @ T_cw[:3, :3].T + T_cw[:3, 3]
        depths = pts_cam[:, 2]
        front = depths > 0.25

        rgb = np.full((h, w, 3), 210, dtype=np.uint8)
        depth_img = np.full((h, w), np.inf, dtype=np.float32)
        inst_img = np.zeros((h, w), dtype=np.int32)

        if np.any(front):
            p_f = pts_cam[front]
            d_f = depths[front]
            c_f = (scene.global_colors[front] * 255.0).astype(np.uint8)
            i_f = scene.gt_instance_labels[front]

            proj = (K @ p_f.T).T
            u = np.round(proj[:, 0] / proj[:, 2]).astype(int)
            v = np.round(proj[:, 1] / proj[:, 2]).astype(int)
            in_b = (u >= 0) & (u < w) & (v >= 0) & (v < h)

            u, v, d_f, c_f, i_f = u[in_b], v[in_b], d_f[in_b], c_f[in_b], i_f[in_b]
            # 从远到近做 3x3 栅格化，确保近处前景物体遮挡背景墙
            order = np.argsort(-d_f)
            for idx in order:
                uu, vv = int(u[idx]), int(v[idx])
                dd = float(d_f[idx])
                y0, y1 = max(0, vv - 2), min(h, vv + 3)
                x0, x1 = max(0, uu - 2), min(w, uu + 3)
                sub_d = depth_img[y0:y1, x0:x1]
                closer = dd < sub_d
                sub_d[closer] = dd
                rgb[y0:y1, x0:x1][closer] = c_f[idx]
                inst_img[y0:y1, x0:x1][closer] = int(i_f[idx])

        depth_img[~np.isfinite(depth_img)] = 0.0

        # 收集当前帧可见的前景实例 2D 真值掩码，供 MockOpenVocabSegmenter 离线全链路测试使用
        gt_2d_instances = []
        id_to_label = {obj.inst_id: obj.label for obj in self.objects}
        for obj_id, label in id_to_label.items():
            mask = inst_img == obj_id
            if int(mask.sum()) >= 30:
                gt_2d_instances.append(
                    {"gt_inst_id": obj_id, "label": label, "mask": mask}
                )

        return FramePacket(
            frame_id=frame_id,
            timestamp=float(frame_id) * 0.5,
            rgb=rgb,
            pose_world_sensor=pose,
            intrinsics=self.intrinsics,
            depth_map=depth_img,
            metadata={"synthetic_gt_2d": gt_2d_instances},
        )

    def iter_frames(self) -> Iterator[FramePacket]:
        """在两个房间内按多视角环绕轨迹生成 10 帧覆盖全部 5 个物体的观测。"""
        scene = self.load_global_scene()
        camera_views = [
            # 房间 0 多角度覆盖 desk + monitor + chair
            (np.array([3.4, 0.8, 1.5]), np.array([1.6, 2.0, 0.7])),
            (np.array([3.4, 2.0, 1.5]), np.array([1.7, 2.0, 0.7])),
            (np.array([3.4, 3.2, 1.5]), np.array([1.7, 2.0, 0.7])),
            (np.array([2.0, 0.4, 1.5]), np.array([1.8, 2.1, 0.8])),
            (np.array([0.5, 3.4, 1.5]), np.array([2.0, 2.0, 0.7])),
            # 房间 1 多角度覆盖 red fire box + black cabinet
            (np.array([4.6, 1.8, 1.4]), np.array([5.7, 3.7, 1.1])),
            (np.array([6.8, 2.2, 1.4]), np.array([5.6, 3.7, 1.1])),
            (np.array([4.6, 2.6, 1.4]), np.array([6.5, 0.9, 0.7])),
            (np.array([7.5, 3.0, 1.5]), np.array([6.4, 0.9, 0.7])),
            (np.array([5.5, 2.8, 1.5]), np.array([6.5, 0.9, 0.7])),
        ]
        for frame_id, (cam_pos, target_pos) in enumerate(camera_views):
            pose = _look_at_pose(cam_pos, target_pos)
            yield self._render_frame(frame_id, pose, scene)

    def load_refer_queries(self) -> List[ReferQuerySample]:
        """提供与合成场景对应的 3 条空间指代检索测试样本。"""
        return [
            ReferQuerySample(
                query_id="syn_q0",
                scene_id=self.scene_id,
                text="the monitor on top of the desk",
                gt_object_id=2,
                gt_bbox_min=list(self.objects[1].min_xyz),
                gt_bbox_max=list(self.objects[1].max_xyz),
                target_class="monitor",
            ),
            ReferQuerySample(
                query_id="syn_q1",
                scene_id=self.scene_id,
                text="the chair next to the desk",
                gt_object_id=3,
                gt_bbox_min=list(self.objects[2].min_xyz),
                gt_bbox_max=list(self.objects[2].max_xyz),
                target_class="chair",
            ),
            ReferQuerySample(
                query_id="syn_q2",
                scene_id=self.scene_id,
                text="the red fire box against the wall",
                gt_object_id=4,
                gt_bbox_min=list(self.objects[3].min_xyz),
                gt_bbox_max=list(self.objects[3].max_xyz),
                target_class="red fire box",
            ),
        ]
