"""ScanNet v2 数据集适配器（完整支持 `.aggregation.json` 实例真值、ScanNet200 映射及
Nr3D / Sr3D / Multi3DRefer / ScanRefer 多模态指代检索标注）。

标准目录结构（解压 `.sens` 后，例如 `/content/work_data/scene0011_00/`）：
- `color/<frame_id>.jpg`
- `depth/<frame_id>.png`（16-bit 毫米深度图，缩放因子 1000.0）
- `pose/<frame_id>.txt`（4x4 矩阵 `T_{world <- cam}`）
- `intrinsic/intrinsic_color.txt` & `intrinsic/intrinsic_depth.txt`
- `<scene_id>_vh_clean_2.ply`（全局重建点云/网格）
- 可选 `<scene_id>_vh_clean_2.labels.ply`（3D 语义真值）
- 可选 `<scene_id>.aggregation.json` + `<scene_id>_vh_clean_2.0.010000.segs.json`（3D 实例真值）
"""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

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
        frame_stride: int = 1,
        max_frames: Optional[int] = None,
        depth_scale: float = 1000.0,
        point_stride: int = 4,
        refer_annotations_path: Optional[str] = None,
        label_map_path: Optional[str] = None,
    ) -> None:
        self.scene_dir = Path(scene_dir)
        super().__init__(scene_id=scene_id or self.scene_dir.name)
        self.frame_stride = max(1, int(frame_stride))
        self.max_frames = max_frames
        self.depth_scale = depth_scale
        self.point_stride = point_stride
        self.refer_annotations_path = refer_annotations_path
        self.label_map_path = label_map_path
        # 缓存每个 ScanNet 原始 objectId -> (bbox_min, bbox_max)，供指代检索精准评测 3D IoU
        self._gt_object_bboxes: Dict[int, Tuple[List[float], List[float]]] = {}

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

    def _load_label_tsv(self) -> Dict[int, str]:
        """解析 `scannetv2-labels.combined.tsv`，构造 `id -> raw_category` 字典。"""
        candidates: List[Path] = []
        if self.label_map_path:
            candidates.append(Path(self.label_map_path))
        candidates.extend(
            [
                self.scene_dir / "scannetv2-labels.combined.tsv",
                self.scene_dir.parent / "scannetv2-labels.combined.tsv",
                self.scene_dir.parent.parent / "scannetv2-labels.combined.tsv",
            ]
        )
        tsv_path = next((p for p in candidates if p.is_file()), None)
        if tsv_path is None:
            return {}

        id_to_name: Dict[int, str] = {0: "unannotated"}
        with open(tsv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for row in reader:
                try:
                    lid = int(row["id"])
                    name = str(row.get("raw_category") or row.get("nyu40class") or "").strip()
                    if name:
                        id_to_name[lid] = name
                except (KeyError, ValueError):
                    continue
        return id_to_name

    def _load_instance_aggregation(
        self, points: np.ndarray
    ) -> Optional[np.ndarray]:
        """解析 `*.aggregation.json` 与 `*.segs.json`，生成逐点 1-based 实例真值与对象 3D 框表。"""
        agg_candidates = [
            self.scene_dir / f"{self.scene_id}.aggregation.json",
            *sorted(self.scene_dir.glob("*.aggregation.json")),
        ]
        seg_candidates = [
            self.scene_dir / f"{self.scene_id}_vh_clean_2.0.010000.segs.json",
            *sorted(self.scene_dir.glob("*.segs.json")),
        ]
        agg_path = next((p for p in agg_candidates if p.is_file()), None)
        seg_path = next((p for p in seg_candidates if p.is_file()), None)
        if agg_path is None or seg_path is None:
            return None

        segs_data = json.loads(seg_path.read_text(encoding="utf-8"))
        seg_indices = np.asarray(segs_data.get("segIndices", []), dtype=np.int32)
        if seg_indices.shape[0] != points.shape[0]:
            return None

        agg_data = json.loads(agg_path.read_text(encoding="utf-8"))
        gt_inst = np.zeros(points.shape[0], dtype=np.int32)
        self._gt_object_bboxes.clear()

        for grp in agg_data.get("segGroups", []):
            raw_obj_id = int(grp["objectId"])
            seg_set = np.asarray(grp.get("segments", []), dtype=np.int32)
            if seg_set.size == 0:
                continue
            mask = np.isin(seg_indices, seg_set)
            if not np.any(mask):
                continue
            # 1-based 实例 ID（0 留给背景/未标注）
            gt_inst[mask] = raw_obj_id + 1
            obj_pts = points[mask]
            self._gt_object_bboxes[raw_obj_id] = (
                obj_pts.min(axis=0).tolist(),
                obj_pts.max(axis=0).tolist(),
            )

        return gt_inst

    def load_global_scene(self) -> GlobalScenePacket:
        """加载 ScanNet 全局重建点云、顶点颜色、法线、语义真值及 `aggregation.json` 实例真值。"""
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

        gt_inst = self._load_instance_aggregation(points)
        label_map = self._load_label_tsv()

        return GlobalScenePacket(
            scene_id=self.scene_id,
            global_points=points,
            global_colors=colors,
            global_normals=normals,
            gt_semantic_labels=gt_sem,
            gt_instance_labels=gt_inst,
            label_id_to_name=label_map,
        )

    def iter_frames(self) -> Iterator[FramePacket]:
        """按帧号升序迭代加载已解包的 ScanNet RGB、深度单帧点云与位姿。"""
        color_dir = self.scene_dir / "color"
        depth_dir = self.scene_dir / "depth"
        pose_dir = self.scene_dir / "pose"
        intr_color_path = self.scene_dir / "intrinsic" / "intrinsic_color.txt"
        intr_depth_path = self.scene_dir / "intrinsic" / "intrinsic_depth.txt"

        if not color_dir.is_dir() or not pose_dir.is_dir():
            sens_files = list(self.scene_dir.glob("*.sens"))
            hint = (
                f"检测到原始 .sens 文件 ({sens_files[0].name})，请先运行 "
                f"`python3 tools/unpack_scannet_sens.py --sens {sens_files[0]} --output-dir {self.scene_dir}` 解包！"
                if sens_files
                else ""
            )
            raise FileNotFoundError(
                f"ScanNet 场景目录缺少 color/ 或 pose/: {self.scene_dir}。{hint}"
            )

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
            intr_frame = intr_color
            intr_frame.orig_width = rgb.shape[1]
            intr_frame.orig_height = rgb.shape[0]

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
                intrinsics=intr_frame,
                local_points=local_pts,
                local_colors=local_cols,
                depth_map=depth_m,
            )
            yielded += 1

    def _build_refer_sample(
        self,
        query_id: str,
        text: str,
        obj_ids: List[int],
        target_class: Optional[str],
    ) -> ReferQuerySample:
        """结合 `_gt_object_bboxes` 构造带精确 3D 包围盒真值的查询样本。"""
        bboxes = [
            self._gt_object_bboxes[oid]
            for oid in obj_ids
            if oid in self._gt_object_bboxes
        ]
        first_id = obj_ids[0] if obj_ids else -1
        bmin, bmax = bboxes[0] if bboxes else (None, None)
        return ReferQuerySample(
            query_id=query_id,
            scene_id=self.scene_id,
            text=text,
            gt_object_id=first_id,
            gt_bbox_min=bmin,
            gt_bbox_max=bmax,
            target_class=target_class,
            gt_object_ids=obj_ids,
            gt_bboxes=bboxes,
        )

    def load_refer_queries(self, max_queries: Optional[int] = None) -> List[ReferQuerySample]:
        """自动兼容加载 Nr3D/Sr3D (`.csv`)、Multi3DRefer (`.json`) 与 ScanRefer (`.json`) 标注。"""
        if not self.refer_annotations_path:
            return []
        path = Path(self.refer_annotations_path)
        if not path.is_file():
            return []

        # 若尚未构建对象 3D 框表，尝试通过全局点云与 aggregation.json 补建
        if not self._gt_object_bboxes:
            try:
                self.load_global_scene()
            except Exception:
                pass

        samples: List[ReferQuerySample] = []
        suffix = path.suffix.lower()

        if suffix == ".csv":
            # Nr3D / Sr3D / Sr3D+ 格式（列：scan_id, target_id, instance_type, utterance）
            with open(path, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for idx, row in enumerate(reader):
                    sid = str(row.get("scan_id") or row.get("scene_id") or "").strip()
                    if sid != self.scene_id:
                        continue
                    try:
                        tid = int(row["target_id"])
                    except (KeyError, ValueError):
                        continue
                    text = str(row.get("utterance") or row.get("description") or "").strip()
                    if not text:
                        continue
                    cls_name = str(row.get("instance_type") or "").strip() or None
                    samples.append(
                        self._build_refer_sample(f"csv_{idx}", text, [tid], cls_name)
                    )
                    if max_queries is not None and len(samples) >= max_queries:
                        break
            return samples

        # JSON 格式：同时兼容 Multi3DRefer (`object_ids`: list) 与 ScanRefer (`object_id`: int/str)
        raw = json.loads(path.read_text(encoding="utf-8"))
        for idx, item in enumerate(raw):
            if str(item.get("scene_id", "")).strip() != self.scene_id:
                continue
            text = str(item.get("description") or item.get("utterance") or "").strip()
            if not text:
                continue

            if "object_ids" in item and isinstance(item["object_ids"], list):
                obj_ids = [int(v) for v in item["object_ids"]]
                if not obj_ids:
                    # Multi3DRefer 包含 zero-target 样本，单目标检索评测跳过空目标
                    continue
            elif "object_id" in item:
                obj_ids = [int(item["object_id"])]
            else:
                continue

            cls_name = str(item.get("object_name") or "").strip() or None
            qid = str(item.get("ann_id", idx))
            samples.append(self._build_refer_sample(qid, text, obj_ids, cls_name))
            if max_queries is not None and len(samples) >= max_queries:
                break

        return samples
