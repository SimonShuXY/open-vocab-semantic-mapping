"""路线 A 全流水线核心数据结构与持久化序列化契约（JSON / NPZ）。

模块职责：
- 统一定义 Stage A1 至 Stage A5 之间传递的强类型数据对象，避免隐式字典键名漂移；
- 提供阶段产物落盘（`.npz` / `.json`）与断点重载能力，支持在 Colab/4090 上跳阶段调试；
- 同时兼容导出 v1 ROS2 导航包所需的 `objectInfo.json` 索引格式。
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class PlaneModel:
    """结构平面几何参数（地面、天花板或墙体）。"""

    plane_id: int
    role: str  # "floor" | "ceiling" | "wall"
    normal: List[float]  # 单位法向量 [a, b, c]
    d: float  # 平面方程 a*x + b*y + c*z + d = 0
    inlier_count: int
    bbox_min: List[float]
    bbox_max: List[float]

    def distance_to_point(self, pt: np.ndarray) -> float:
        """计算三维点到该平面的垂直距离（米）。"""
        n = np.asarray(self.normal, dtype=np.float64)
        return float(abs(np.dot(n, pt) + self.d) / max(np.linalg.norm(n), 1e-8))


@dataclass
class GeometryDecompositionResult:
    """Stage A1 输出：全局点云结构平面分离与 3D Superpoints 过分割结果。"""

    points: np.ndarray  # (N, 3) float64
    colors: Optional[np.ndarray]  # (N, 3) float32 [0, 1]
    normals: np.ndarray  # (N, 3) float32 单位法向量
    ground_mask: np.ndarray  # (N,) bool
    ceiling_mask: np.ndarray  # (N,) bool
    wall_mask: np.ndarray  # (N,) bool
    walls: List[PlaneModel]  # 提取出的墙体平面列表
    superpoint_ids: np.ndarray  # (N,) int32，背景结构点标为 -1，前景点 >= 0

    def save(self, cache_dir: str) -> str:
        """将 Stage A1 产物缓存为 `stage1_geometry.npz` 与 `stage1_walls.json`。"""
        out = Path(cache_dir)
        out.mkdir(parents=True, exist_ok=True)
        npz_path = out / "stage1_geometry.npz"
        np.savez_compressed(
            str(npz_path),
            points=self.points.astype(np.float32),
            colors=(
                self.colors.astype(np.float32)
                if self.colors is not None
                else np.empty((0, 3), dtype=np.float32)
            ),
            normals=self.normals.astype(np.float32),
            ground_mask=self.ground_mask,
            ceiling_mask=self.ceiling_mask,
            wall_mask=self.wall_mask,
            superpoint_ids=self.superpoint_ids.astype(np.int32),
        )
        (out / "stage1_walls.json").write_text(
            json.dumps([asdict(w) for w in self.walls], indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return str(npz_path)

    @classmethod
    def load(cls, cache_dir: str) -> "GeometryDecompositionResult":
        """从缓存目录恢复 Stage A1 产物以支持断点续跑。"""
        out = Path(cache_dir)
        data = np.load(str(out / "stage1_geometry.npz"))
        raw_walls = json.loads((out / "stage1_walls.json").read_text(encoding="utf-8"))
        colors = data["colors"]
        return cls(
            points=data["points"].astype(np.float64),
            colors=colors if colors.shape[0] > 0 else None,
            normals=data["normals"].astype(np.float32),
            ground_mask=data["ground_mask"].astype(bool),
            ceiling_mask=data["ceiling_mask"].astype(bool),
            wall_mask=data["wall_mask"].astype(bool),
            walls=[PlaneModel(**w) for w in raw_walls],
            superpoint_ids=data["superpoint_ids"].astype(np.int32),
        )


@dataclass
class ViewObservation:
    """物体节点在单个关键帧中的高质量观测记录（用于 Top-K 视角与共视关系复核）。"""

    frame_id: int
    side: str
    score: float
    coverage: float
    centerness: float
    is_border_truncated: bool
    view_direction: List[float]  # 物体中心指向相机的单位方向向量（用于视角多样性约束）
    bbox_xyxy: List[float]
    crop_path: Optional[str] = None
    context_path: Optional[str] = None


@dataclass
class ObjectNode:
    """3D 场景图中的物体节点（包含几何、语义属性、代表视角与多模态嵌入向量）。"""

    node_id: int
    category: str
    confidence: float
    point_indices: List[int]
    superpoint_ids: List[int]
    bbox_min: List[float]
    bbox_max: List[float]
    centroid: List[float]
    extent: List[float]
    room_id: int = -1
    color_desc: str = ""
    material_desc: str = ""
    state_desc: str = ""
    affordance: str = ""
    caption: str = ""
    synonyms: List[str] = field(default_factory=list)
    observed_frame_ids: List[int] = field(default_factory=list)
    top_views: List[ViewObservation] = field(default_factory=list)
    # 多模态向量单独序列化至 node_embeddings.npz，不直接塞进 JSON 文本
    clip_visual_emb: Optional[np.ndarray] = field(default=None, repr=False)
    clip_text_emb: Optional[np.ndarray] = field(default=None, repr=False)
    dino_visual_emb: Optional[np.ndarray] = field(default=None, repr=False)

    def to_json_dict(self) -> Dict[str, object]:
        """转为紧凑可读的 JSON 字典（省略大数组字段 `point_indices` 与特征向量）。"""
        return {
            "node_id": self.node_id,
            "ID": f"{self.category}-{self.node_id}",
            "category": self.category,
            "confidence": round(float(self.confidence), 4),
            "room_id": self.room_id,
            "num_points": len(self.point_indices),
            "superpoint_ids": self.superpoint_ids,
            "bbox_min": [round(float(v), 4) for v in self.bbox_min],
            "bbox_max": [round(float(v), 4) for v in self.bbox_max],
            "centroid": [round(float(v), 4) for v in self.centroid],
            "extent": [round(float(v), 4) for v in self.extent],
            "attributes": {
                "color": self.color_desc,
                "material": self.material_desc,
                "state": self.state_desc,
                "affordance": self.affordance,
                "synonyms": self.synonyms,
            },
            "caption": self.caption,
            "observed_frame_ids": self.observed_frame_ids,
            "top_views": [asdict(v) for v in self.top_views],
        }


@dataclass
class RoomNode:
    """3D 场景图中的房间节点（包含空间范围、功能类型与包含的物体 ID 列表）。"""

    room_id: int
    room_type: str
    bbox_min: List[float]
    bbox_max: List[float]
    centroid: List[float]
    area_m2: float
    object_ids: List[int] = field(default_factory=list)
    caption: str = ""
    room_text_emb: Optional[np.ndarray] = field(default=None, repr=False)

    def to_json_dict(self) -> Dict[str, object]:
        return {
            "room_id": self.room_id,
            "room_type": self.room_type,
            "bbox_min": [round(float(v), 4) for v in self.bbox_min],
            "bbox_max": [round(float(v), 4) for v in self.bbox_max],
            "centroid": [round(float(v), 4) for v in self.centroid],
            "area_m2": round(float(self.area_m2), 3),
            "object_ids": self.object_ids,
            "caption": self.caption,
        }


@dataclass
class SpatialEdge:
    """物体之间或物体与墙面/房间之间的空间与语义关系边。"""

    subject_id: int  # 主语物体 node_id
    predicate: str  # on_top_of | inside | next_to | against_wall | hanging_on | under | facing ...
    object_id: int  # 宾语物体 node_id（对墙面等结构关系约定为 -1）
    confidence: float
    source: str = "geometry"  # "geometry" | "geometry+vlm"
    distance_m: float = 0.0
    covisible_frame_id: Optional[int] = None
    som_image_path: Optional[str] = None


@dataclass
class RetrievalResult:
    """多模态检索引擎返回的单条命中结果。"""

    node_id: int
    category: str
    score: float
    room_id: int
    centroid: List[float]
    bbox_min: List[float]
    bbox_max: List[float]
    caption: str
    reason: str = ""


@dataclass
class SceneGraph:
    """路线 A 最终产出的层次化三维场景图对象（支持多模态检索与 ROS2 兼容导出）。"""

    scene_id: str
    objects: List[ObjectNode] = field(default_factory=list)
    rooms: List[RoomNode] = field(default_factory=list)
    edges: List[SpatialEdge] = field(default_factory=list)
    walls: List[PlaneModel] = field(default_factory=list)
    metadata: Dict[str, object] = field(default_factory=dict)

    def get_object(self, node_id: int) -> Optional[ObjectNode]:
        for obj in self.objects:
            if obj.node_id == node_id:
                return obj
        return None

    def get_room(self, room_id: int) -> Optional[RoomNode]:
        for room in self.rooms:
            if room.room_id == room_id:
                return room
        return None

    def save(self, output_dir: str) -> Tuple[str, str]:
        """将完整场景图保存为 `scene_graph.json`、`node_embeddings.npz` 及 ROS2 兼容 `objectInfo.json`。"""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        sg_dict = {
            "scene_id": self.scene_id,
            "metadata": self.metadata,
            "rooms": [r.to_json_dict() for r in self.rooms],
            "objects": [o.to_json_dict() for o in self.objects],
            "edges": [asdict(e) for e in self.edges],
            "walls": [asdict(w) for w in self.walls],
        }
        sg_path = out / "scene_graph.json"
        sg_path.write_text(
            json.dumps(sg_dict, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        # 保存多模态嵌入矩阵与点云下标映射
        emb_payload: Dict[str, np.ndarray] = {}
        if self.objects:
            emb_payload["object_ids"] = np.array(
                [o.node_id for o in self.objects], dtype=np.int32
            )
            if all(o.clip_visual_emb is not None for o in self.objects):
                emb_payload["clip_visual"] = np.stack(
                    [o.clip_visual_emb for o in self.objects], axis=0
                ).astype(np.float32)
            if all(o.clip_text_emb is not None for o in self.objects):
                emb_payload["clip_text"] = np.stack(
                    [o.clip_text_emb for o in self.objects], axis=0
                ).astype(np.float32)
            if all(o.dino_visual_emb is not None for o in self.objects):
                emb_payload["dino_visual"] = np.stack(
                    [o.dino_visual_emb for o in self.objects], axis=0
                ).astype(np.float32)
        if self.rooms and all(r.room_text_emb is not None for r in self.rooms):
            emb_payload["room_ids"] = np.array(
                [r.room_id for r in self.rooms], dtype=np.int32
            )
            emb_payload["room_text"] = np.stack(
                [r.room_text_emb for r in self.rooms], axis=0
            ).astype(np.float32)

        emb_path = out / "node_embeddings.npz"
        np.savez_compressed(str(emb_path), **emb_payload)

        # 同步生成向后兼容 v1 ROS2 `semantic_nav_py` 的 objectInfo.json
        grouped: Dict[str, List[Dict[str, object]]] = {}
        for obj in self.objects:
            grouped.setdefault(obj.category, []).append(
                {
                    "ID": f"{obj.category}-{obj.node_id}",
                    "class": obj.category,
                    "location(xyz)": obj.centroid,
                    "bbox2D": [obj.bbox_min[:2], obj.bbox_max[:2]],
                    "bbox3D": {"min_bound": obj.bbox_min, "max_bound": obj.bbox_max},
                    "room_id": obj.room_id,
                    "caption": obj.caption,
                    "image instance store path": [
                        v.crop_path for v in obj.top_views if v.crop_path
                    ],
                }
            )
        (out / "objectInfo.json").write_text(
            json.dumps(list(grouped.values()), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        return str(sg_path), str(emb_path)

    @classmethod
    def load(cls, output_dir: str) -> "SceneGraph":
        """从目录加载 `scene_graph.json` 与 `node_embeddings.npz` 还原可检索的 `SceneGraph`。"""
        out = Path(output_dir)
        sg_dict = json.loads((out / "scene_graph.json").read_text(encoding="utf-8"))
        emb_file = out / "node_embeddings.npz"
        emb_data = np.load(str(emb_file)) if emb_file.is_file() else {}

        id_to_row: Dict[int, int] = {}
        if "object_ids" in emb_data:
            for row, oid in enumerate(emb_data["object_ids"].tolist()):
                id_to_row[int(oid)] = row

        objects: List[ObjectNode] = []
        for raw_obj in sg_dict.get("objects", []):
            oid = int(raw_obj["node_id"])
            attrs = raw_obj.get("attributes", {})
            views = [ViewObservation(**v) for v in raw_obj.get("top_views", [])]
            row = id_to_row.get(oid)
            objects.append(
                ObjectNode(
                    node_id=oid,
                    category=str(raw_obj["category"]),
                    confidence=float(raw_obj.get("confidence", 1.0)),
                    point_indices=[],
                    superpoint_ids=[int(s) for s in raw_obj.get("superpoint_ids", [])],
                    bbox_min=[float(v) for v in raw_obj["bbox_min"]],
                    bbox_max=[float(v) for v in raw_obj["bbox_max"]],
                    centroid=[float(v) for v in raw_obj["centroid"]],
                    extent=[float(v) for v in raw_obj["extent"]],
                    room_id=int(raw_obj.get("room_id", -1)),
                    color_desc=str(attrs.get("color", "")),
                    material_desc=str(attrs.get("material", "")),
                    state_desc=str(attrs.get("state", "")),
                    affordance=str(attrs.get("affordance", "")),
                    synonyms=list(attrs.get("synonyms", [])),
                    caption=str(raw_obj.get("caption", "")),
                    observed_frame_ids=[int(f) for f in raw_obj.get("observed_frame_ids", [])],
                    top_views=views,
                    clip_visual_emb=(
                        emb_data["clip_visual"][row]
                        if (row is not None and "clip_visual" in emb_data)
                        else None
                    ),
                    clip_text_emb=(
                        emb_data["clip_text"][row]
                        if (row is not None and "clip_text" in emb_data)
                        else None
                    ),
                    dino_visual_emb=(
                        emb_data["dino_visual"][row]
                        if (row is not None and "dino_visual" in emb_data)
                        else None
                    ),
                )
            )

        room_id_to_row: Dict[int, int] = {}
        if "room_ids" in emb_data:
            for row, rid in enumerate(emb_data["room_ids"].tolist()):
                room_id_to_row[int(rid)] = row

        rooms: List[RoomNode] = []
        for raw_r in sg_dict.get("rooms", []):
            rid = int(raw_r["room_id"])
            r_row = room_id_to_row.get(rid)
            rooms.append(
                RoomNode(
                    room_id=rid,
                    room_type=str(raw_r["room_type"]),
                    bbox_min=[float(v) for v in raw_r["bbox_min"]],
                    bbox_max=[float(v) for v in raw_r["bbox_max"]],
                    centroid=[float(v) for v in raw_r["centroid"]],
                    area_m2=float(raw_r.get("area_m2", 0.0)),
                    object_ids=[int(i) for i in raw_r.get("object_ids", [])],
                    caption=str(raw_r.get("caption", "")),
                    room_text_emb=(
                        emb_data["room_text"][r_row]
                        if (r_row is not None and "room_text" in emb_data)
                        else None
                    ),
                )
            )

        edges = [SpatialEdge(**e) for e in sg_dict.get("edges", [])]
        walls = [PlaneModel(**w) for w in sg_dict.get("walls", [])]
        return cls(
            scene_id=str(sg_dict.get("scene_id", "unknown")),
            objects=objects,
            rooms=rooms,
            edges=edges,
            walls=walls,
            metadata=dict(sg_dict.get("metadata", {})),
        )
