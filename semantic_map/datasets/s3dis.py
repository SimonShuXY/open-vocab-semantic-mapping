"""S3DIS（Stanford 3D Indoor Spaces）纯三维全局点云适配器。

注意：`Stanford3dDataset_v1.2` 仅包含按 Area/Room/Annotations 组织的 3D 彩色点云与
精确语义/实例/房间真值，不含逐帧 RGB 相机图像流。在本项目中专用于验证路线 A 的
Stage A1（法线约束 RANSAC 地面/墙体分离与 3D Superpoints 过分割）与纯几何规则。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from semantic_map.datasets.base import (
    BaseDatasetAdapter,
    FramePacket,
    GlobalScenePacket,
)


S3DIS_CLASSES: Dict[str, int] = {
    "clutter": 0,
    "floor": 1,
    "wall": 2,
    "ceiling": 3,
    "beam": 4,
    "column": 5,
    "window": 6,
    "door": 7,
    "table": 8,
    "chair": 9,
    "sofa": 10,
    "bookcase": 11,
    "board": 12,
}


class S3DISAdapter(BaseDatasetAdapter):
    """读取 S3DIS 单个 Room 目录或整个 Area 目录的全局点云与真值标注。"""

    def __init__(self, area_or_room_dir: str, scene_id: Optional[str] = None) -> None:
        self.root = Path(area_or_room_dir)
        super().__init__(scene_id=scene_id or self.root.name)

    def _collect_room_dirs(self) -> List[Path]:
        if (self.root / "Annotations").is_dir():
            return [self.root]
        return sorted(
            [p for p in self.root.iterdir() if p.is_dir() and (p / "Annotations").is_dir()]
        )

    def load_global_scene(self) -> GlobalScenePacket:
        """读取全部 `Annotations/*.txt`，返回带语义、实例与房间真值的全局点云。"""
        room_dirs = self._collect_room_dirs()
        if not room_dirs:
            raise FileNotFoundError(f"在 {self.root} 中未找到 S3DIS Annotations 目录")

        pts_list: List[np.ndarray] = []
        col_list: List[np.ndarray] = []
        sem_list: List[np.ndarray] = []
        inst_list: List[np.ndarray] = []
        room_list: List[np.ndarray] = []

        inst_counter = 1
        for room_idx, room_dir in enumerate(room_dirs):
            ann_dir = room_dir / "Annotations"
            for txt_file in sorted(ann_dir.glob("*.txt")):
                cls_name = txt_file.stem.split("_")[0].lower()
                sem_id = S3DIS_CLASSES.get(cls_name, 0)
                data = np.loadtxt(str(txt_file), dtype=np.float64)
                if data.ndim == 1:
                    data = data[None, :]
                n = data.shape[0]
                pts_list.append(data[:, :3])
                col_list.append((data[:, 3:6] / 255.0).astype(np.float32))
                sem_list.append(np.full(n, sem_id, dtype=np.int32))
                inst_list.append(np.full(n, inst_counter, dtype=np.int32))
                room_list.append(np.full(n, room_idx, dtype=np.int32))
                inst_counter += 1

        return GlobalScenePacket(
            scene_id=self.scene_id,
            global_points=np.vstack(pts_list),
            global_colors=np.vstack(col_list),
            gt_semantic_labels=np.concatenate(sem_list),
            gt_instance_labels=np.concatenate(inst_list),
            gt_room_labels=np.concatenate(room_list),
            label_id_to_name={v: k for k, v in S3DIS_CLASSES.items()},
        )

    def iter_frames(self) -> Iterator[FramePacket]:
        """S3DIS 原始点云集不含 RGB 相机序列，返回空迭代器。"""
        return iter(())
