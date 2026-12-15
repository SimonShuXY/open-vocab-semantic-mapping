"""稀疏单帧激光雷达数据集（SemanticKITTI 与 nuScenes v1.0-mini）流式适配器。

专用于压测路线 B 在稀疏单帧 LiDAR + 彩色相机外参投影 + 动态车辆/行人环境下的
稳定性、抗飞点与 Raycasting 动态清理效果。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import cv2
import numpy as np

from semantic_map.datasets.base import FramePacket, OnlineDatasetAdapter
from semantic_map.mapping.camera_model import CameraIntrinsics


def _parse_kitti_calib(calib_path: Path) -> Dict[str, np.ndarray]:
    """解析 KITTI Odometry `calib.txt` 中的 P2 投影矩阵与 Tr (velodyne -> cam0) 外参。"""
    data: Dict[str, np.ndarray] = {}
    for line in calib_path.read_text(encoding="utf-8").splitlines():
        if ":" not in line:
            continue
        key, vals = line.split(":", 1)
        arr = np.fromstring(vals.strip(), sep=" ", dtype=np.float64)
        data[key.strip()] = arr
    return data


class SemanticKITTIOnlineAdapter(OnlineDatasetAdapter):
    """SemanticKITTI 单帧 64 线 LiDAR + 前视左彩色相机（image_2）流式适配器。

    预期序列目录结构（如 `sequences/00/`）：
        sequences/00/
        ├── velodyne/000000.bin, ...
        ├── image_2/000000.png, ...
        ├── calib.txt
        └── poses.txt
    """

    def __init__(self, sequence_dir: str) -> None:
        self.seq_dir = Path(sequence_dir)
        self.velo_dir = self.seq_dir / "velodyne"
        self.img_dir = self.seq_dir / "image_2"
        if not self.velo_dir.is_dir() or not self.img_dir.is_dir():
            raise FileNotFoundError(
                f"SemanticKITTI 序列目录缺少 velodyne/ 或 image_2/: {self.seq_dir}"
            )

        calib = _parse_kitti_calib(self.seq_dir / "calib.txt")
        p2 = calib["P2"].reshape(3, 4)
        tr_velo_cam0 = np.eye(4, dtype=np.float64)
        tr_velo_cam0[:3, :4] = calib["Tr"].reshape(3, 4)

        # 由 P2 左上 3x3 获取内参，由最后一列推导 cam0 -> cam2 平移偏移
        K = p2[:, :3]
        t_cam2_cam0 = np.linalg.inv(K) @ p2[:, 3]
        T_cam2_cam0 = np.eye(4, dtype=np.float64)
        T_cam2_cam0[:3, 3] = t_cam2_cam0

        self.T_cam2_velo = T_cam2_cam0 @ tr_velo_cam0
        self.T_cam0_velo = tr_velo_cam0
        self.intrinsics = CameraIntrinsics(K=K, D=np.zeros(4, dtype=np.float64))

        # poses.txt 给出的是 cam0 到 world 的变换，转换为 velodyne -> world
        raw_poses = np.loadtxt(str(self.seq_dir / "poses.txt"), dtype=np.float64)
        self.poses_world_velo: List[np.ndarray] = []
        for row in raw_poses:
            T_w_cam0 = np.eye(4, dtype=np.float64)
            T_w_cam0[:3, :4] = row.reshape(3, 4)
            self.poses_world_velo.append(T_w_cam0 @ self.T_cam0_velo)

        self.velo_files = sorted(self.velo_dir.glob("*.bin"))
        self.img_files = sorted(self.img_dir.glob("*.png"))
        self.n_frames = min(
            len(self.poses_world_velo), len(self.velo_files), len(self.img_files)
        )

    def __len__(self) -> int:
        return self.n_frames

    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        yielded = 0
        for idx in range(0, self.n_frames, max(1, frame_stride)):
            if max_frames is not None and yielded >= max_frames:
                break

            rgb_bgr = cv2.imread(str(self.img_files[idx]), cv2.IMREAD_COLOR)
            if rgb_bgr is None:
                continue
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            scan = np.fromfile(str(self.velo_files[idx]), dtype=np.float32).reshape(-1, 4)
            local_pts = scan[:, :3]

            yield FramePacket(
                frame_id=idx,
                timestamp=float(idx) * 0.1,
                rgb=rgb,
                local_points=local_pts,
                pose_world_sensor=self.poses_world_velo[idx],
                intrinsics=self.intrinsics,
                extrinsic_sensor_cam=self.T_cam2_velo,
                side="front_left",
            )
            yielded += 1


class _LightweightNuScenesReader:
    """零第三方依赖的 nuScenes JSON 表读取器（兼容 Python 3.13 / NumPy 2.x 环境）。

    当 `nuscenes-devkit` 未安装或因旧版 `Shapely<2.0` 依赖冲突无法导入时，直接读取
    `v1.0-mini/*.json` 元数据并构建与 `NuScenes.get()` 等价的索引表。
    """

    def __init__(self, version: str, dataroot: Path) -> None:
        meta_dir = dataroot / version
        if not meta_dir.is_dir():
            raise FileNotFoundError(f"nuScenes 元数据目录不存在: {meta_dir}")

        def _load(name: str) -> List[dict]:
            p = meta_dir / f"{name}.json"
            if not p.is_file():
                raise FileNotFoundError(f"缺少 nuScenes 元数据文件: {p}")
            return json.loads(p.read_text(encoding="utf-8"))

        self.scene: List[dict] = _load("scene")
        tables: Dict[str, Dict[str, dict]] = {}
        for tname in ("sample", "sample_data", "calibrated_sensor", "ego_pose", "sensor"):
            rows = _load(tname)
            tables[tname] = {row["token"]: row for row in rows}

        # 与官方 NuScenes.__make_reverse_index__ 一致：把关键帧 sample_data 挂载到 sample['data'][channel]
        for s in tables["sample"].values():
            s.setdefault("data", {})
        for sd in tables["sample_data"].values():
            if not sd.get("is_key_frame", False):
                continue
            cs = tables["calibrated_sensor"].get(sd["calibrated_sensor_token"])
            if cs is None:
                continue
            sensor = tables["sensor"].get(cs["sensor_token"])
            if sensor is None:
                continue
            sample = tables["sample"].get(sd["sample_token"])
            if sample is not None:
                sample["data"][sensor["channel"]] = sd["token"]

        self._tables = tables

    def get(self, table_name: str, token: str) -> dict:
        return self._tables[table_name][token]


class NuScenesMiniOnlineAdapter(OnlineDatasetAdapter):
    """nuScenes v1.0-mini 多目相机 + 32 线单帧稀疏 LiDAR 流式适配器。

    优先尝试官方 `nuscenes-devkit`；若环境未安装或遇到 Python 3.13 / Shapely 版本冲突，
    自动无缝回退至内置零依赖 `_LightweightNuScenesReader` 直接解析 `v1.0-mini/*.json`。
    默认遍历首个场景的 `CAM_FRONT`（可扩展 6 路环视相机列表）与同步 `LIDAR_TOP` 单帧扫描。
    """

    def __init__(
        self,
        dataroot: str,
        version: str = "v1.0-mini",
        scene_index: int = 0,
        cameras: Optional[List[str]] = None,
    ) -> None:
        self.dataroot = Path(dataroot)
        self.version = version
        self.scene_index = int(scene_index)
        self.cameras = cameras or ["CAM_FRONT"]

        try:
            from nuscenes.nuscenes import NuScenes

            self.nusc = NuScenes(version=version, dataroot=str(self.dataroot), verbose=False)
        except Exception:
            self.nusc = _LightweightNuScenesReader(version=version, dataroot=self.dataroot)

        scene = self.nusc.scene[self.scene_index]
        self.sample_tokens: List[str] = []
        tok = scene["first_sample_token"]
        while tok:
            self.sample_tokens.append(tok)
            tok = self.nusc.get("sample", tok)["next"]

    def __len__(self) -> int:
        return len(self.sample_tokens) * len(self.cameras)

    @staticmethod
    def _pose_from_record(rec: dict) -> np.ndarray:
        from scipy.spatial.transform import Rotation

        # nuScenes 四元数顺序为 [w, x, y, z]，需转换为 SciPy 的 [x, y, z, w]
        qw, qx, qy, qz = rec["rotation"]
        mat = np.eye(4, dtype=np.float64)
        mat[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        mat[:3, 3] = np.asarray(rec["translation"], dtype=np.float64)
        return mat

    def iter_frames(
        self, frame_stride: int = 1, max_frames: Optional[int] = None
    ) -> Iterator[FramePacket]:
        yielded = 0
        for s_idx, sample_tok in enumerate(self.sample_tokens[:: max(1, frame_stride)]):
            sample = self.nusc.get("sample", sample_tok)
            lidar_data = self.nusc.get("sample_data", sample["data"]["LIDAR_TOP"])
            lidar_cs = self.nusc.get("calibrated_sensor", lidar_data["calibrated_sensor_token"])
            lidar_ego = self.nusc.get("ego_pose", lidar_data["ego_pose_token"])

            T_ego_lidar = self._pose_from_record(lidar_cs)
            T_world_ego_l = self._pose_from_record(lidar_ego)
            T_world_lidar = T_world_ego_l @ T_ego_lidar

            # nuScenes LiDAR 点云每点 5 个 float32: (x, y, z, intensity, ring_index)
            lidar_path = self.dataroot / lidar_data["filename"]
            local_pts = np.fromfile(str(lidar_path), dtype=np.float32).reshape(-1, 5)[:, :3]

            for cam_name in self.cameras:
                if max_frames is not None and yielded >= max_frames:
                    return
                cam_data = self.nusc.get("sample_data", sample["data"][cam_name])
                cam_cs = self.nusc.get("calibrated_sensor", cam_data["calibrated_sensor_token"])
                cam_ego = self.nusc.get("ego_pose", cam_data["ego_pose_token"])

                T_ego_cam = self._pose_from_record(cam_cs)
                T_world_ego_c = self._pose_from_record(cam_ego)
                T_world_cam = T_world_ego_c @ T_ego_cam
                T_cam_lidar = np.linalg.inv(T_world_cam) @ T_world_lidar

                K = np.asarray(cam_cs["camera_intrinsic"], dtype=np.float64).reshape(3, 3)
                rgb_bgr = cv2.imread(str(self.dataroot / cam_data["filename"]), cv2.IMREAD_COLOR)
                if rgb_bgr is None:
                    continue
                rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)

                yield FramePacket(
                    frame_id=s_idx * 10 + self.cameras.index(cam_name),
                    timestamp=float(lidar_data["timestamp"]) * 1e-6,
                    rgb=rgb,
                    local_points=local_pts,
                    pose_world_sensor=T_world_lidar,
                    intrinsics=CameraIntrinsics(K=K, D=np.zeros(4, dtype=np.float64)),
                    extrinsic_sensor_cam=T_cam_lidar,
                    side=cam_name.lower(),
                )
                yielded += 1
