"""ScanNet v2 公开数据集流式在线适配器与真实 3D 实例真值加载器。

预期目录结构（使用 `tools/unpack_scannet_sens.py` 解包 `.sens` 后即可直接运行）：
    scene0000_00/
    ├── color/0.jpg, 10.jpg, ...
    ├── depth/0.png, 10.png, ...
    ├── pose/0.txt, 10.txt, ...
    ├── intrinsic/intrinsic_color.txt
    ├── intrinsic/intrinsic_depth.txt
    ├── scene0000_00_vh_clean_2.ply                   # 仅评测期读取顶点坐标
    ├── scene0000_00_vh_clean_2.labels.ply            # 仅评测期读取 NYU40 语义真值
    ├── scene0000_00_vh_clean_2.0.010000.segs.json    # 仅评测期用于映射 3D 实例真值
    └── scene0000_00.aggregation.json                 # 仅评测期用于映射 3D 实例真值与原始类别名

核心设计：
- 在线建图阶段仅通过 `iter_frames()` 输出单帧 `FramePacket`，严禁访问全局 `.ply`；
- 离线评测阶段通过 `load_eval_ground_truth(target_name_to_value, background_labels)` 将
  ScanNet 的 NYU40 语义标注与 `.aggregation.json + .segs.json` 实例真值精确对齐到当前
  配置的离散类别 ID 空间，从而真实计算 3D `mIoU`、`AP@25`、`AP@50`、`Merge Rate` 与 `Split Rate`。
"""

from __future__ import annotations

import csv
import json
import os
import struct
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_map.datasets.base import (
    EvaluationGroundTruth,
    FramePacket,
    OnlineDatasetAdapter,
    SparseLiDARSimulator,
    depth_to_local_pointcloud,
)
from semantic_map.mapping.camera_model import (
    CameraIntrinsics,
    load_pinhole_intrinsics,
)


# ScanNet 标准 NYU40 离散标签 ID -> 规范英文类别名映射
NYU40_ID_TO_CLASS: Dict[int, str] = {
    1: "wall",
    2: "floor",
    3: "cabinet",
    4: "bed",
    5: "chair",
    6: "sofa",
    7: "table",
    8: "door",
    9: "window",
    10: "bookshelf",
    11: "picture",
    12: "counter",
    13: "blinds",
    14: "desk",
    15: "shelves",
    16: "curtain",
    17: "dresser",
    18: "pillow",
    19: "mirror",
    20: "floor mat",
    21: "clothes",
    22: "ceiling",
    23: "books",
    24: "refrigerator",
    25: "television",
    26: "paper",
    27: "towel",
    28: "shower curtain",
    29: "box",
    30: "whiteboard",
    31: "person",
    32: "nightstand",
    33: "toilet",
    34: "sink",
    35: "lamp",
    36: "bathtub",
    37: "bag",
    38: "otherstructure",
    39: "otherfurniture",
    40: "otherprop",
}

# 常见同义词别名映射（兼容配置字典中的别名如 people <-> person, black cabinet -> cabinet）
CLASS_SYNONYM_ALIASES: Dict[str, Tuple[str, ...]] = {
    "people": ("person", "people", "pedestrian"),
    "person": ("person", "people", "pedestrian"),
    "television": ("television", "tv", "monitor"),
    "cabinet": ("cabinet", "black cabinet", "kitchen cabinet", "file cabinet", "wardrobe"),
    "desk": ("desk", "office desk"),
    "table": ("table", "coffee table", "dining table", "end table"),
    "chair": ("chair", "armchair", "office chair", "stool"),
    "sofa": ("sofa", "couch"),
}


def load_scannet_tsv_raw_to_nyu40(tsv_path: Path) -> Dict[str, str]:
    """从 `scannetv2-labels.combined.tsv` 解析 `raw_category -> nyu40class` 映射表。"""
    mapping: Dict[str, str] = {}
    if not tsv_path.is_file():
        return mapping
    with open(tsv_path, "r", encoding="utf-8", errors="ignore") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            raw_cat = (row.get("raw_category") or "").strip().lower()
            nyu40_cls = (row.get("nyu40class") or "").strip().lower()
            if raw_cat and nyu40_cls:
                mapping[raw_cat] = nyu40_cls
    return mapping


def _map_label_name_to_target_id(
    raw_name: str,
    target_name_to_value: Dict[str, int],
    raw_to_nyu40: Optional[Dict[str, str]] = None,
) -> int:
    """将 ScanNet 原始标签名或 NYU40 类名稳健映射到目标配置字典的离散整数值（未命中返回 0）。"""
    lower_target = {k.strip().lower(): int(v) for k, v in target_name_to_value.items()}
    name = raw_name.strip().lower()

    if name in lower_target:
        return lower_target[name]

    # 先通过官方 TSV 归一化到 NYU40 类别名再查表
    nyu_name = (raw_to_nyu40 or {}).get(name, name)
    if nyu_name in lower_target:
        return lower_target[nyu_name]

    # 同义词与子串回退匹配（如 "person" -> "people"）
    for target_key, target_val in lower_target.items():
        if target_val == 0:
            continue
        aliases = CLASS_SYNONYM_ALIASES.get(target_key, (target_key,))
        if nyu_name in aliases or name in aliases:
            return target_val
    return 0


def _read_ply_vertices_and_labels(ply_path: Path) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """读取 ScanNet PLY 顶点坐标 `(N, 3)` 与可选 `label` 属性（优先用 `plyfile`，无依赖时回退原生二进制解析）。"""
    try:
        from plyfile import PlyData

        ply = PlyData.read(str(ply_path))
        v = ply["vertex"].data
        pts = np.stack([v["x"], v["y"], v["z"]], axis=-1).astype(np.float32)
        labels = v["label"].astype(np.int32) if "label" in v.dtype.names else None
        return pts, labels
    except ImportError:
        pass

    # 零第三方依赖二进制小端 PLY 顶点读取器（兼容标准 ScanNet `_vh_clean_2(.labels).ply`）
    ply_type_map = {
        "char": ("b", 1),
        "int8": ("b", 1),
        "uchar": ("B", 1),
        "uint8": ("B", 1),
        "short": ("h", 2),
        "int16": ("h", 2),
        "ushort": ("H", 2),
        "uint16": ("H", 2),
        "int": ("i", 4),
        "int32": ("i", 4),
        "uint": ("I", 4),
        "uint32": ("I", 4),
        "float": ("f", 4),
        "float32": ("f", 4),
        "double": ("d", 8),
        "float64": ("d", 8),
    }
    n_vertices = 0
    in_vertex = False
    props: List[Tuple[str, str]] = []
    fmt = "binary_little_endian"

    with open(ply_path, "rb") as f:
        while True:
            line_b = f.readline()
            if not line_b:
                raise ValueError(f"PLY 文件头不完整: {ply_path}")
            line = line_b.decode("ascii", errors="ignore").strip()
            if line.startswith("format "):
                fmt = line.split()[1]
            elif line.startswith("element "):
                parts = line.split()
                in_vertex = parts[1] == "vertex"
                if in_vertex:
                    n_vertices = int(parts[2])
            elif line.startswith("property ") and in_vertex:
                parts = line.split()
                if parts[1] == "list":
                    continue
                props.append((parts[1], parts[2]))
            elif line == "end_header":
                break

        if fmt != "binary_little_endian":
            raise ImportError(
                f"读取 {fmt} 格式 PLY 需要安装 plyfile: pip install plyfile"
            )

        struct_fmt = "<" + "".join(ply_type_map[t][0] for t, _ in props)
        stride_bytes = struct.calcsize(struct_fmt)
        prop_names = [name for _, name in props]
        ix, iy, iz = prop_names.index("x"), prop_names.index("y"), prop_names.index("z")
        ilbl = prop_names.index("label") if "label" in prop_names else -1

        raw = f.read(n_vertices * stride_bytes)
        pts = np.empty((n_vertices, 3), dtype=np.float32)
        labels = np.empty((n_vertices,), dtype=np.int32) if ilbl >= 0 else None

        unpack_fn = struct.Struct(struct_fmt).unpack_from
        for i in range(n_vertices):
            vals = unpack_fn(raw, i * stride_bytes)
            pts[i, 0] = vals[ix]
            pts[i, 1] = vals[iy]
            pts[i, 2] = vals[iz]
            if labels is not None:
                labels[i] = int(vals[ilbl])
        return pts, labels


class ScanNetOnlineAdapter(OnlineDatasetAdapter):
    """严格流式输出 ScanNet 单帧 RGB + 单帧深度反投影点云，并提供真实 3D 实例 GT 评测对齐。"""

    def __init__(
        self,
        scene_dir: str,
        depth_scale: float = 1000.0,
        pixel_stride: int = 2,
        sparse_simulator: Optional[SparseLiDARSimulator] = None,
        label_tsv_path: Optional[str] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        self.color_dir = self.scene_dir / "color"
        self.depth_dir = self.scene_dir / "depth"
        self.pose_dir = self.scene_dir / "pose"
        self.depth_scale = float(depth_scale)
        self.pixel_stride = int(pixel_stride)
        self.sparse_simulator = sparse_simulator
        self.label_tsv_path = Path(label_tsv_path) if label_tsv_path else self._locate_label_tsv()

        if not self.color_dir.is_dir() or not self.depth_dir.is_dir():
            sens_files = list(self.scene_dir.glob("*.sens"))
            hint = (
                f"\n提示：检测到未解包的原始文件 {sens_files[0].name}，"
                f"请先执行:\n  python3 tools/unpack_scannet_sens.py --sens-path {sens_files[0]} --output-dir {self.scene_dir} --stride 10"
                if sens_files
                else ""
            )
            raise FileNotFoundError(
                f"ScanNet 场景目录缺少 color/ 或 depth/ 子目录: {self.scene_dir}{hint}"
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

    def _locate_label_tsv(self) -> Optional[Path]:
        """自动在场景目录或其父/祖父目录查找 `scannetv2-labels.combined.tsv`。"""
        for cand_dir in (self.scene_dir, self.scene_dir.parent, self.scene_dir.parent.parent):
            cand = cand_dir / "scannetv2-labels.combined.tsv"
            if cand.is_file():
                return cand
        return None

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

            # 将 RGB 对齐到深度图分辨率，保证逐像素投影与掩码对齐精准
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

    def load_eval_ground_truth(
        self,
        target_name_to_value: Optional[Dict[str, int]] = None,
        background_labels: Sequence[int] = (0, 1, 2),
    ) -> Optional[EvaluationGroundTruth]:
        """离线评测专用：构建与目标类别空间对齐的 ScanNet 真实 3D 语义与实例真值。

        解析逻辑：
        1. 从 `*_vh_clean_2.labels.ply`（或 `*_vh_clean_2.ply`）读取全部顶点与 NYU40 语义 ID；
        2. 若存在 `*.aggregation.json` 与 `*.segs.json`，将 `segGroups` 映射为逐顶点真实 3D 实例 ID；
        3. 若传入 `target_name_to_value`，利用 `scannetv2-labels.combined.tsv` + NYU40 类别表将语义
           标签精确映射至当前配置字典 ID 空间，并将背景结构类（如 wall/floor）的实例 ID 置 0，
           保证 `AP@25 / AP@50 / Merge Rate / Split Rate` 仅在真实前景物体上计算。
        """
        label_plys = sorted(self.scene_dir.glob("*_vh_clean_2.labels.ply"))
        clean_plys = sorted(self.scene_dir.glob("*_vh_clean_2.ply"))
        ply_path = label_plys[0] if label_plys else (clean_plys[0] if clean_plys else None)
        if ply_path is None:
            return None

        pts, raw_nyu_labels = _read_ply_vertices_and_labels(ply_path)
        n_verts = pts.shape[0]
        raw_to_nyu40 = (
            load_scannet_tsv_raw_to_nyu40(self.label_tsv_path)
            if self.label_tsv_path is not None
            else {}
        )

        # 1) 语义真值映射至目标类别空间
        if raw_nyu_labels is None:
            sem_aligned = np.zeros(n_verts, dtype=np.int32)
        elif target_name_to_value is None:
            sem_aligned = raw_nyu_labels.copy()
        else:
            nyu_to_target = {
                nyu_id: _map_label_name_to_target_id(nyu_cls, target_name_to_value, raw_to_nyu40)
                for nyu_id, nyu_cls in NYU40_ID_TO_CLASS.items()
            }
            sem_aligned = np.zeros(n_verts, dtype=np.int32)
            for nyu_id, tgt_val in nyu_to_target.items():
                if tgt_val > 0:
                    sem_aligned[raw_nyu_labels == nyu_id] = tgt_val

        # 2) 解析 .aggregation.json + .segs.json 构建精确逐顶点 3D 实例 ID 真值
        inst_labels = np.zeros(n_verts, dtype=np.int32)
        agg_files = sorted(self.scene_dir.glob("*.aggregation.json"))
        seg_files = sorted(self.scene_dir.glob("*.segs.json"))
        bg_set = set(int(v) for v in background_labels)

        if agg_files and seg_files:
            agg_data = json.loads(agg_files[0].read_text(encoding="utf-8"))
            seg_data = json.loads(seg_files[0].read_text(encoding="utf-8"))
            seg_indices = np.asarray(seg_data.get("segIndices", []), dtype=np.int32)

            if seg_indices.shape[0] == n_verts:
                # 预建 segment_id -> 顶点下标数组，避免 O(num_groups * N) 扫描
                seg_to_verts: Dict[int, List[int]] = {}
                for v_idx, s_id in enumerate(seg_indices):
                    seg_to_verts.setdefault(int(s_id), []).append(v_idx)

                next_fg_inst_id = 1
                for group in agg_data.get("segGroups", []):
                    raw_label = str(group.get("label", ""))
                    group_segs = group.get("segments", [])
                    vert_idxs: List[int] = []
                    for s_id in group_segs:
                        vert_idxs.extend(seg_to_verts.get(int(s_id), []))
                    if not vert_idxs:
                        continue

                    idx_arr = np.asarray(vert_idxs, dtype=np.int32)
                    if target_name_to_value is not None:
                        mapped_sem = _map_label_name_to_target_id(
                            raw_label, target_name_to_value, raw_to_nyu40
                        )
                        if mapped_sem > 0:
                            sem_aligned[idx_arr] = mapped_sem
                        # 仅对前景目标赋予正整数实例 ID；背景类（wall/floor/未关注类）保持 0
                        if mapped_sem > 0 and mapped_sem not in bg_set:
                            inst_labels[idx_arr] = next_fg_inst_id
                            next_fg_inst_id += 1
                    else:
                        inst_labels[idx_arr] = next_fg_inst_id
                        next_fg_inst_id += 1

        return EvaluationGroundTruth(
            gt_points=pts,
            gt_semantic_labels=sem_aligned,
            gt_instance_labels=inst_labels,
        )
