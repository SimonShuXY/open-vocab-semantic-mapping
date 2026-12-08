"""相机内外参管理、ROS2 TF 文本解析与 3D-2D 统一投影模块。

该模块将原本分散在 `map_builder.py` 与 `bbox3D.py` 中的内外参加载、里程计正则解析
以及点云投影逻辑收敛为单一可信来源（Single Source of Truth），确保建图投影与
3D 包围盒回投图像使用完全一致的外参变换链与鱼眼/针孔成像模型。
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from semantic_map.config import (
    CameraConfig,
    MatrixTransformConfig,
    QuaternionTransformConfig,
)


# 预编译用于解析 ROS2 TFMessage 文本快照的正则表达式
TF_MESSAGE_PATTERN = re.compile(
    r"TFMessage\(transforms=\[geometry_msgs\.msg\.TransformStamped"
    r"\(header=std_msgs\.msg\.Header\(stamp=builtin_interfaces\.msg\.Time"
    r"\(sec=(\d+), nanosec=(\d+)\), frame_id='([^']+)'\), "
    r"child_frame_id='([^']+)', transform=geometry_msgs\.msg\.Transform"
    r"\(translation=geometry_msgs\.msg\.Vector3\(x=([-0-9.eE+-]+), "
    r"y=([-0-9.eE+-]+), z=([-0-9.eE+-]+)\), "
    r"rotation=geometry_msgs\.msg\.Quaternion"
    r"\(x=([-0-9.eE+-]+), y=([-0-9.eE+-]+), z=([-0-9.eE+-]+), w=([-0-9.eE+-]+)\)\)\)\]\)"
)


def build_transform_from_quat(
    quat_xyzw: Sequence[float] | np.ndarray,
    translation_xyz: Sequence[float] | np.ndarray,
    invert: bool = False,
) -> np.ndarray:
    """由四元数 `[x, y, z, w]` 和三维平移向量构造 4x4 齐次刚体变换矩阵。

    Args:
        quat_xyzw: 四元数 `[qx, qy, qz, qw]`（内部自动归一化）。
        translation_xyz: 平移向量 `[tx, ty, tz]`。
        invert: 是否返回该变换的逆矩阵。

    Returns:
        形状为 (4, 4) 的 float64 齐次变换矩阵。
    """
    quat = np.asarray(quat_xyzw, dtype=np.float64)
    norm = np.linalg.norm(quat)
    if norm == 0:
        raise ValueError("四元数模长不能为 0")
    quat = quat / norm

    rot = Rotation.from_quat(quat).as_matrix()
    trans = np.asarray(translation_xyz, dtype=np.float64).reshape(3, 1)

    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = rot
    mat[:3, 3:4] = trans
    return np.linalg.inv(mat) if invert else mat


def build_transform_from_matrix(
    rotation: Sequence[Sequence[float]] | np.ndarray,
    translation: Sequence[float] | np.ndarray,
) -> np.ndarray:
    """由 3x3 旋转矩阵与 3 维平移向量构造 4x4 齐次变换矩阵。"""
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = np.asarray(rotation, dtype=np.float64).reshape(3, 3)
    mat[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return mat


def parse_tf_message_text(text: str) -> Optional[Dict[str, object]]:
    """解析单条导出的 ROS2 `TFMessage` 文本。

    Returns:
        包含 `frame_id`, `child_frame_id`, `translation`, `rotation`（xyzw）的字典；
        若文本不匹配则返回 None。
    """
    match = TF_MESSAGE_PATTERN.search(text.strip())
    if not match:
        return None

    (
        sec,
        nsec,
        frame_id,
        child_frame_id,
        tx,
        ty,
        tz,
        qx,
        qy,
        qz,
        qw,
    ) = match.groups()
    return {
        "sec": int(sec),
        "nanosec": int(nsec),
        "frame_id": frame_id,
        "child_frame_id": child_frame_id,
        "translation": (float(tx), float(ty), float(tz)),
        "rotation": (float(qx), float(qy), float(qz), float(qw)),
    }


def load_one_odom(path: str) -> Optional[np.ndarray]:
    """读取单个 TF 文本文件或 4x4 纯矩阵文本文件，返回 `T_world_base` 位姿矩阵。

    兼容两种常见格式：
    - 机器人真机导出的 ROS2 `TFMessage(...)` 文本；
    - ScanNet 风格的 4x4 空白分隔浮点矩阵文件。
    """
    text = Path(path).read_text(encoding="utf-8").strip()
    parsed = parse_tf_message_text(text)
    if parsed is not None:
        return build_transform_from_quat(
            parsed["rotation"], parsed["translation"], invert=False
        )

    # 回退：尝试按 4x4 文本矩阵解析（ScanNet 位姿格式）
    try:
        mat = np.loadtxt(path, dtype=np.float64)
        if mat.shape == (4, 4) and np.all(np.isfinite(mat)):
            return mat
    except Exception:
        pass
    return None


def load_all_odoms(pose_dir: str) -> List[Tuple[int, np.ndarray]]:
    """遍历位姿目录并按时间戳文件名升序加载所有有效位姿矩阵 `T_world_base`。

    对于真机 ROS2 TF 目录，仅保留 `frame_id == 'odom'` 且
    `child_frame_id in ('base_link', 'baselink')` 的记录；对于 ScanNet 纯矩阵目录，
    直接按帧号升序加载所有合法 4x4 矩阵。

    Returns:
        列表 `[(timestamp_or_frame_id, pose_4x4), ...]`。
    """
    folder = Path(pose_dir)
    if not folder.is_dir():
        raise FileNotFoundError(f"位姿目录不存在: {pose_dir}")

    fnames = [f for f in os.listdir(folder) if f.endswith(".txt")]
    fnames.sort(key=lambda fn: int(os.path.splitext(fn)[0]))

    results: List[Tuple[int, np.ndarray]] = []
    for fn in fnames:
        full_path = folder / fn
        text = full_path.read_text(encoding="utf-8").strip()
        timestamp = int(os.path.splitext(fn)[0])

        parsed = parse_tf_message_text(text)
        if parsed is not None:
            if parsed["frame_id"] == "odom" and parsed["child_frame_id"] in (
                "base_link",
                "baselink",
            ):
                pose = build_transform_from_quat(
                    parsed["rotation"], parsed["translation"], invert=False
                )
                results.append((timestamp, pose))
            continue

        # 兼容 ScanNet 4x4 矩阵格式
        try:
            mat = np.loadtxt(str(full_path), dtype=np.float64)
            if mat.shape == (4, 4) and np.all(np.isfinite(mat)):
                results.append((timestamp, mat))
        except Exception:
            continue

    return results


@dataclass
class CameraIntrinsics:
    """单目相机内参矩阵、畸变系数与标定原始分辨率。"""

    K: np.ndarray
    D: np.ndarray
    orig_width: Optional[int] = None
    orig_height: Optional[int] = None

    def get_scaled_K(
        self,
        img_size: Optional[Tuple[int, int]] = None,
        explicit_scale: Optional[float] = None,
    ) -> np.ndarray:
        """按显式缩放系数或实际图像尺寸返回适配后的 3x3 内参矩阵。

        Args:
            img_size: 实际图像尺寸 `(H, W)`。
            explicit_scale: 显式缩放因子（如 `0.25`）；为 None 时按实际图像宽高自动推算。

        Returns:
            缩放后的 3x3 float64 内参矩阵。
        """
        K_scaled = self.K.astype(np.float64).copy()
        if explicit_scale is not None:
            K_scaled[:2, :] *= float(explicit_scale)
            return K_scaled

        if (
            img_size is not None
            and self.orig_height
            and self.orig_width
            and self.orig_height > 0
            and self.orig_width > 0
        ):
            h, w = img_size
            scale_x = float(w) / float(self.orig_width)
            scale_y = float(h) / float(self.orig_height)
            K_scaled[0, :] *= scale_x
            K_scaled[1, :] *= scale_y
        return K_scaled


def load_pinhole_intrinsics(txt_path: str) -> CameraIntrinsics:
    """加载 ScanNet 风格的 4x4（或 3x3）针孔相机内参文本文件。"""
    raw = np.loadtxt(txt_path, dtype=np.float64)
    K = raw.reshape(4, 4)[:3, :3] if raw.size == 16 else raw.reshape(3, 3)
    return CameraIntrinsics(K=K, D=np.zeros(4, dtype=np.float64))


def load_fisheye_calibration(
    json_path: str,
) -> Tuple[CameraIntrinsics, Optional[CameraIntrinsics]]:
    """从机器人标定 `calibration.json` 加载左/右鱼眼相机原始内参与畸变参数。

    注意：返回的是**未缩放**的原始内参矩阵，缩放由 `CameraIntrinsics.get_scaled_K`
    按配置或图像实际分辨率统一处理，避免不同模块各自硬编码乘 0.25 导致失配。
    """
    with open(json_path, "r", encoding="utf-8") as f:
        calib = json.load(f)

    def _parse_cam(cam_dict: dict) -> CameraIntrinsics:
        intr = cam_dict["intrinsic"]
        dist = cam_dict["distortion"]["params"]
        K = np.array(
            [
                [intr["fl_x"], 0.0, intr["cx"]],
                [0.0, intr["fl_y"], intr["cy"]],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        D = np.array([dist["k1"], dist["k2"], dist["k3"], dist["k4"]], dtype=np.float64)
        return CameraIntrinsics(
            K=K,
            D=D,
            orig_width=cam_dict.get("width"),
            orig_height=cam_dict.get("height"),
        )

    cameras = calib.get("cameras", [])
    if not cameras:
        raise ValueError(f"标定文件中缺少 cameras 字段: {json_path}")

    left = _parse_cam(cameras[0])
    right = _parse_cam(cameras[1]) if len(cameras) > 1 else None
    return left, right


class CameraRig:
    """机器人传感器塔（底盘 → 激光雷达 → 左/右相机）统一几何投影器。

    坐标系约定：
    - `pose_base2world`（$T_{w \\leftarrow b}$）：将底盘系点变换至世界系（里程计系）。
    - `T_base_lidar`（$T_{l \\leftarrow b}$）：将底盘系点变换至激光雷达系。
    - `T_lidar_cam`（$T_{c \\leftarrow l}$）：将激光雷达系点变换至指定侧相机光心系。
    因此世界系点云到相机坐标系的完整变换为：
        $$T_{c \\leftarrow w} = T_{c \\leftarrow l} \\cdot T_{l \\leftarrow b} \\cdot (T_{w \\leftarrow b})^{-1}$$
    """

    def __init__(
        self,
        camera_cfg: CameraConfig,
        left_intrinsics: CameraIntrinsics,
        right_intrinsics: Optional[CameraIntrinsics] = None,
    ) -> None:
        self.cfg = camera_cfg
        self.left_intrinsics = left_intrinsics
        self.right_intrinsics = right_intrinsics

        self.T_base_lidar = build_transform_from_quat(
            camera_cfg.base_to_lidar.quaternion_xyzw,
            camera_cfg.base_to_lidar.translation_xyz,
            invert=camera_cfg.base_to_lidar.invert,
        )
        self.T_lidar_cam: Dict[str, np.ndarray] = {
            "left": build_transform_from_matrix(
                camera_cfg.lidar_to_left_cam.rotation,
                camera_cfg.lidar_to_left_cam.translation,
            ),
            "right": build_transform_from_matrix(
                camera_cfg.lidar_to_right_cam.rotation,
                camera_cfg.lidar_to_right_cam.translation,
            ),
        }

    @classmethod
    def from_calibration_file(
        cls, camera_cfg: CameraConfig, calibration_path: str
    ) -> "CameraRig":
        """根据配置中的相机模型类型自动从标定文件构造 CameraRig。"""
        if camera_cfg.model_type == "fisheye" or calibration_path.endswith(".json"):
            left_intr, right_intr = load_fisheye_calibration(calibration_path)
        else:
            left_intr = load_pinhole_intrinsics(calibration_path)
            right_intr = None
        return cls(camera_cfg, left_intr, right_intr)

    def get_intrinsics(self, side: str = "left") -> CameraIntrinsics:
        """获取指定侧相机的原始内参与畸变对象。"""
        if side == "left":
            return self.left_intrinsics
        if side == "right" and self.right_intrinsics is not None:
            return self.right_intrinsics
        raise ValueError(f"未加载 '{side}' 侧相机的标定参数")

    def compute_world_to_cam(
        self, pose_base2world: np.ndarray, side: str = "left"
    ) -> np.ndarray:
        """计算从世界坐标系到指定相机坐标系的 4x4 齐次变换矩阵。"""
        world_to_base = np.linalg.inv(pose_base2world)
        return self.T_lidar_cam[side] @ self.T_base_lidar @ world_to_base

    def world_to_camera_points(
        self,
        points_world: np.ndarray,
        pose_base2world: np.ndarray,
        side: str = "left",
    ) -> np.ndarray:
        """将世界系点云 (N, 3) 变换至指定相机坐标系 (N, 3)。"""
        T_cam_world = self.compute_world_to_cam(pose_base2world, side=side)
        rot = T_cam_world[:3, :3]
        trans = T_cam_world[:3, 3]
        return points_world @ rot.T + trans

    def project_camera_points(
        self,
        points_cam: np.ndarray,
        img_size: Tuple[int, int],
        side: str = "left",
    ) -> np.ndarray:
        """将已在相机坐标系下的 3D 点 (M, 3) 投影为像素坐标 (M, 2)（浮点）。"""
        intr = self.get_intrinsics(side)
        K = intr.get_scaled_K(
            img_size=img_size, explicit_scale=self.cfg.intrinsic_scale
        )

        if self.cfg.model_type == "fisheye":
            pts_reshaped = np.ascontiguousarray(points_cam, dtype=np.float64).reshape(
                -1, 1, 3
            )
            rvec = np.zeros((3, 1), dtype=np.float64)
            tvec = np.zeros((3, 1), dtype=np.float64)
            pts_2d, _ = cv2.fisheye.projectPoints(
                objectPoints=pts_reshaped,
                rvec=rvec,
                tvec=tvec,
                K=K,
                D=intr.D,
            )
            return pts_2d.reshape(-1, 2)

        # 标准针孔相机透视投影
        proj = (K @ points_cam.T).T
        z_safe = np.where(np.abs(proj[:, 2:3]) < 1e-8, 1e-8, proj[:, 2:3])
        return proj[:, :2] / z_safe

    def project_points_to_image(
        self,
        points_world: np.ndarray,
        pose_base2world: np.ndarray,
        img_size: Tuple[int, int],
        side: str = "left",
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """将全局世界点云投影至单帧图像平面，过滤无效点并对同像素冲突保留最近深度点。

        Args:
            points_world: 全局点云坐标，形状 (N, 3)。
            pose_base2world: 当前帧机器人位姿矩阵 `T_world_base`，形状 (4, 4)。
            img_size: 当前图像/掩码尺寸 `(H, W)`。
            side: 相机侧别 (`"left"` 或 `"right"`)。

        Returns:
            (uv, idxs, depths):
            - `uv`: (K, 2) int 有效像素坐标 `[u, v]`
            - `idxs`: (K,) int 对应点在 `points_world` 中的原始下标
            - `depths`: (K,) float 对应点在相机光心坐标系下的深度 $Z$
        """
        n_pts = points_world.shape[0]
        h, w = img_size
        idxs = np.arange(n_pts)

        # 1) 变换至相机坐标系并仅投影相机前方（Z > 0）的点，避免后方点畸变折返
        pts_cam = self.world_to_camera_points(points_world, pose_base2world, side=side)
        depths = pts_cam[:, 2]
        front_mask = depths > 0.0
        if not np.any(front_mask):
            return (
                np.empty((0, 2), dtype=int),
                np.empty((0,), dtype=int),
                np.empty((0,), dtype=np.float64),
            )

        pts_cam_front = pts_cam[front_mask]
        depths_front = depths[front_mask]
        idxs_front = idxs[front_mask]

        # 2) 按鱼眼或针孔模型投影至像素平面
        uv_float = self.project_camera_points(pts_cam_front, img_size=img_size, side=side)
        uv_int = np.round(uv_float).astype(int)

        in_bounds = (
            (uv_int[:, 0] >= 0)
            & (uv_int[:, 0] < w)
            & (uv_int[:, 1] >= 0)
            & (uv_int[:, 1] < h)
        )
        uv_valid = uv_int[in_bounds]
        depths_valid = depths_front[in_bounds]
        idxs_valid = idxs_front[in_bounds]

        if uv_valid.shape[0] == 0:
            return uv_valid, idxs_valid, depths_valid

        # 3) 按深度升序排列后对同一像素位置去重，仅保留最靠近相机的前景点
        linear_idx = uv_valid[:, 1] * w + uv_valid[:, 0]
        sort_idx = np.argsort(depths_valid)
        linear_sorted = linear_idx[sort_idx]
        _, unique_first = np.unique(linear_sorted, return_index=True)

        selected = sort_idx[unique_first]
        return uv_valid[selected], idxs_valid[selected], depths_valid[selected]
