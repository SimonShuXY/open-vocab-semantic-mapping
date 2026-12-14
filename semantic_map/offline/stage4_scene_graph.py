"""路线 A Stage A4：房间切分、“楼层—房间—物体”拓扑构建与两阶段空间关系确认。

上游输入：
- Stage A1 的 `GeometryDecompositionResult`（地面、墙体平面列表）
- Stage A3 富化后的 `List[ObjectNode]`
- 关键帧图像字典 `frame_map` 及可选 `VLMClient`

下游输出：
- 完整层次化三维场景图 `SceneGraph`（包含 `RoomNode` 列表、`ObjectNode` 房间归属与
  经几何规则 + 共视帧 Set-of-Mark VLM 确认的 `SpatialEdge` 关系边）

核心算法：
1. **房间切分**：将地面与墙体投影至 2D 占据栅格，利用自由空间欧氏距离变换与形态学腐蚀断开
   窄门洞连接，再经 Voronoi 最近种子扩张将所有地面与物体精确归属至独立房间；
2. **房间功能推理**：基于房内标志性物体组合先验（及可选 VLM）判定房间类型（office / corridor /
   kitchen / bedroom / living_room）并编码房间级语义向量；
3. **两阶段空间关系确认**：
   - 阶段一：纯 3D 几何规则判定 `on_top_of`、`under`、`inside`、`next_to`、`against_wall / hanging_on`；
   - 阶段二：为候选物体对寻找最佳共视关键帧，绘制 Set-of-Mark (`[1]`, `[2]`) 彩色标注图并
     支持 VLM 复核关系真伪与补充细粒度关系（如 `facing` / `tucked_under`）。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, label as cc_label

from semantic_map.datasets.base import FramePacket
from semantic_map.offline.schema import (
    GeometryDecompositionResult,
    ObjectNode,
    PlaneModel,
    RoomNode,
    SceneGraph,
    SpatialEdge,
)
from semantic_map.perception.feature_extractor import BaseFeatureExtractor


def _xy_overlap_area(
    a_min: List[float], a_max: List[float], b_min: List[float], b_max: List[float]
) -> float:
    """计算两个 3D AABB 在水平 XY 平面上的投影交集面积（平方米）。"""
    dx = max(0.0, min(a_max[0], b_max[0]) - max(a_min[0], b_min[0]))
    dy = max(0.0, min(a_max[1], b_max[1]) - max(a_min[1], b_min[1]))
    return dx * dy


def _aabb_surface_distance(
    a_min: List[float], a_max: List[float], b_min: List[float], b_max: List[float]
) -> float:
    """计算两个 3D AABB 之间的最小外表面欧氏距离（相交或包含时为 0）。"""
    dx = max(0.0, a_min[0] - b_max[0], b_min[0] - a_max[0])
    dy = max(0.0, a_min[1] - b_max[1], b_min[1] - a_max[1])
    dz = max(0.0, a_min[2] - b_max[2], b_min[2] - a_max[2])
    return float(np.sqrt(dx * dx + dy * dy + dz * dz))


def _aabb_3d_intersection_volume(
    a_min: List[float], a_max: List[float], b_min: List[float], b_max: List[float]
) -> float:
    dx = max(0.0, min(a_max[0], b_max[0]) - max(a_min[0], b_min[0]))
    dy = max(0.0, min(a_max[1], b_max[1]) - max(a_min[1], b_min[1]))
    dz = max(0.0, min(a_max[2], b_max[2]) - max(a_min[2], b_min[2]))
    return dx * dy * dz


def _infer_room_type_from_objects(categories: List[str]) -> str:
    """根据房间内包含的标志性物体组合启发式推理房间功能类型。"""
    cat_set = {c.lower() for c in categories}
    if any(k in cat_set for k in ("bed", "pillow", "nightstand")):
        return "bedroom"
    if any(k in cat_set for k in ("refrigerator", "microwave", "stove", "sink")):
        return "kitchen"
    if any(k in cat_set for k in ("toilet", "bathtub", "shower")):
        return "bathroom"
    if any(k in cat_set for k in ("desk", "monitor", "bookshelf")):
        return "office"
    if any(k in cat_set for k in ("sofa", "television", "coffee table")):
        return "living_room"
    if any(k in cat_set for k in ("red fire box", "fire extinguisher", "black cabinet")):
        return "corridor"
    return "indoor_room"


class SceneGraphBuilder:
    """Stage A4 执行器：构建“房间—物体”层次结构并确认物体间空间关系边。"""

    def __init__(
        self,
        cfg: Dict[str, object],
        feature_extractor: BaseFeatureExtractor,
        vlm_client=None,
    ) -> None:
        self.cfg = cfg
        self.feature_extractor = feature_extractor
        self.vlm_client = vlm_client

    def segment_rooms(
        self, geom: GeometryDecompositionResult, objects: List[ObjectNode]
    ) -> List[RoomNode]:
        """基于 2D 地面占据栅格与墙体障碍距离变换切分独立房间，并绑定物体归属。"""
        res = float(self.cfg.get("room_grid_resolution", 0.10))
        min_area = float(self.cfg.get("room_min_area_m2", 2.0))
        erosion_r = float(self.cfg.get("room_erosion_radius_m", 0.45))

        floor_pts = geom.points[geom.ground_mask]
        if floor_pts.shape[0] < 20:
            floor_pts = geom.points

        x_min, y_min = float(floor_pts[:, 0].min()) - res, float(floor_pts[:, 1].min()) - res
        x_max, y_max = float(floor_pts[:, 0].max()) + res, float(floor_pts[:, 1].max()) + res
        w_cells = max(4, int(np.ceil((x_max - x_min) / res)))
        h_cells = max(4, int(np.ceil((y_max - y_min) / res)))

        # 1) 栅格化地面可通行区域与墙体障碍线
        floor_grid = np.zeros((h_cells, w_cells), dtype=bool)
        fx = np.clip(np.floor((floor_pts[:, 0] - x_min) / res).astype(int), 0, w_cells - 1)
        fy = np.clip(np.floor((floor_pts[:, 1] - y_min) / res).astype(int), 0, h_cells - 1)
        floor_grid[fy, fx] = True
        # 轻度闭运算填补地面采样小孔洞
        floor_grid = (
            cv2.morphologyEx(
                floor_grid.astype(np.uint8) * 255,
                cv2.MORPH_CLOSE,
                np.ones((3, 3), dtype=np.uint8),
            )
            > 0
        )

        wall_grid = np.zeros((h_cells, w_cells), dtype=bool)
        wall_pts = geom.points[geom.wall_mask]
        if wall_pts.shape[0] > 0:
            wx = np.clip(np.floor((wall_pts[:, 0] - x_min) / res).astype(int), 0, w_cells - 1)
            wy = np.clip(np.floor((wall_pts[:, 1] - y_min) / res).astype(int), 0, h_cells - 1)
            wall_grid[wy, wx] = True

        free_space = floor_grid & (~wall_grid)
        # 2) 计算自由空间到墙体/边界的欧氏距离场，以 erosion_r 阈值断开窄门洞
        dist_field = distance_transform_edt(free_space) * res
        room_cores = dist_field > erosion_r
        core_labels, n_cores = cc_label(room_cores)

        # 过滤面积过小的假房间核
        valid_core_ids = [
            cid
            for cid in range(1, n_cores + 1)
            if float(np.count_nonzero(core_labels == cid)) * (res * res) >= min_area * 0.25
        ]

        room_grid = np.zeros((h_cells, w_cells), dtype=np.int32)
        if not valid_core_ids:
            # 退化为单一整屋房间
            room_grid[floor_grid] = 1
            valid_core_ids = [1]
        else:
            # 利用最近邻 Voronoi 扩张将门洞及墙边地面归属至最近房间核
            seed_mask = np.isin(core_labels, valid_core_ids)
            _, nearest_idx = distance_transform_edt(~seed_mask, return_indices=True)
            expanded = core_labels[nearest_idx[0], nearest_idx[1]]
            # 重新编号为连续 0..P-1（1-based 存入 grid 以便 0 表示非房间区）
            remap = {old_id: new_id for new_id, old_id in enumerate(valid_core_ids, start=1)}
            for old_id, new_id in remap.items():
                room_grid[(expanded == old_id) & floor_grid] = new_id

        # 3) 将每个 ObjectNode 映射至所属房间
        room_to_objs: Dict[int, List[ObjectNode]] = {}
        for obj in objects:
            ox = int(np.clip(np.floor((obj.centroid[0] - x_min) / res), 0, w_cells - 1))
            oy = int(np.clip(np.floor((obj.centroid[1] - y_min) / res), 0, h_cells - 1))
            rid_1based = int(room_grid[oy, ox])
            if rid_1based == 0:
                # 若物体贴墙落在边界格上，在局部 5x5 邻域取众数房间 ID
                patch = room_grid[max(0, oy - 2) : oy + 3, max(0, ox - 2) : ox + 3]
                nz = patch[patch > 0]
                rid_1based = int(Counter(nz.tolist()).most_common(1)[0][0]) if nz.size > 0 else 1
            obj.room_id = rid_1based - 1
            room_to_objs.setdefault(obj.room_id, []).append(obj)

        # 4) 构造 RoomNode 列表并计算房间属性与语义向量
        z_floor = float(np.percentile(floor_pts[:, 2], 10))
        z_top = float(np.percentile(geom.points[:, 2], 98))
        rooms: List[RoomNode] = []

        for rid_1based in sorted(int(v) for v in np.unique(room_grid) if v > 0):
            rid = rid_1based - 1
            ys, xs = np.where(room_grid == rid_1based)
            area_m2 = float(ys.size) * (res * res)
            if area_m2 < min_area and rid not in room_to_objs:
                continue

            r_xmin = x_min + float(xs.min()) * res
            r_xmax = x_min + float(xs.max() + 1) * res
            r_ymin = y_min + float(ys.min()) * res
            r_ymax = y_min + float(ys.max() + 1) * res
            r_objs = room_to_objs.get(rid, [])
            r_cats = [o.category for o in r_objs]
            r_type = _infer_room_type_from_objects(r_cats)
            caption = (
                f"A {r_type} (area {area_m2:.1f} m^2) containing: "
                + (", ".join(sorted(set(r_cats))) if r_cats else "open floor space")
                + "."
            )
            rooms.append(
                RoomNode(
                    room_id=rid,
                    room_type=r_type,
                    bbox_min=[r_xmin, r_ymin, z_floor],
                    bbox_max=[r_xmax, r_ymax, z_top],
                    centroid=[(r_xmin + r_xmax) * 0.5, (r_ymin + r_ymax) * 0.5, (z_floor + z_top) * 0.5],
                    area_m2=area_m2,
                    object_ids=[o.node_id for o in r_objs],
                    caption=caption,
                    room_text_emb=self.feature_extractor.encode_text_clip(
                        f"{r_type} {caption}"
                    ),
                )
            )
        return rooms

    def _render_som_covisible_image(
        self,
        sub: ObjectNode,
        obj: ObjectNode,
        frame: FramePacket,
        som_dir: Path,
    ) -> Optional[Tuple[str, np.ndarray]]:
        """在最佳共视帧上叠加 Set-of-Mark (`[1]` 红框主语, `[2]` 蓝框宾语) 标注图。"""
        sub_view = next((v for v in sub.top_views if v.frame_id == frame.frame_id), None)
        obj_view = next((v for v in obj.top_views if v.frame_id == frame.frame_id), None)
        if sub_view is None or obj_view is None:
            return None

        vis = frame.rgb.copy()
        for tag, view, color in (
            ("[1]", sub_view, (220, 40, 40)),
            ("[2]", obj_view, (40, 100, 230)),
        ):
            x0, y0, x1, y1 = [int(round(v)) for v in view.bbox_xyxy]
            cv2.rectangle(vis, (x0, y0), (x1, y1), color, 2)
            cv2.putText(
                vis,
                tag,
                (x0, max(16, y0 - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )

        som_dir.mkdir(parents=True, exist_ok=True)
        out_path = som_dir / f"som_s{sub.node_id}_o{obj.node_id}_f{frame.frame_id}.jpg"
        cv2.imwrite(str(out_path), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
        return str(out_path), vis

    def _verify_edge_with_vlm(
        self, edge: SpatialEdge, sub: ObjectNode, obj: ObjectNode, som_rgb: np.ndarray
    ) -> SpatialEdge:
        """可选阶段二：用 Set-of-Mark 共视图调用 VLM 复核并精炼空间关系谓词。"""
        if not bool(self.cfg.get("enable_vlm_relation_verify", False)) or self.vlm_client is None:
            return edge

        prompt = (
            f"In this image, [1] (red box) is '{sub.category}' and [2] (blue box) is '{obj.category}'. "
            f"Geometric analysis suggests the spatial relation: [1] {edge.predicate} [2]. "
            "Verify if this is visually true. Respond ONLY with valid JSON: "
            '{"valid": true/false, "refined_predicate": "<predicate>", "confidence": 0.0-1.0}.'
        )
        try:
            raw = self.vlm_client(prompt, Image.fromarray(som_rgb))
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                if not bool(parsed.get("valid", True)):
                    edge.confidence = 0.0
                else:
                    edge.predicate = str(parsed.get("refined_predicate", edge.predicate))
                    edge.confidence = float(parsed.get("confidence", edge.confidence))
                    edge.source = "geometry+vlm"
        except Exception as exc:
            print(f"[StageA4] SoM-VLM 关系校验失败 ({sub.node_id}->{obj.node_id}): {exc}")
        return edge

    def extract_spatial_relations(
        self,
        geom: GeometryDecompositionResult,
        objects: List[ObjectNode],
        frame_map: Dict[int, FramePacket],
        som_output_dir: str,
    ) -> List[SpatialEdge]:
        """两阶段空间关系抽取：3D 几何规则候选边 + 共视帧 Set-of-Mark VLM 确认。"""
        support_z_gap = float(self.cfg.get("support_z_gap_m", 0.10))
        support_xy_ratio = float(self.cfg.get("support_xy_overlap_ratio", 0.45))
        inside_ratio = float(self.cfg.get("inside_containment_ratio", 0.65))
        near_dist_max = float(self.cfg.get("near_surface_dist_m", 0.80))
        wall_dist_max = float(self.cfg.get("wall_attach_dist_m", 0.18))
        under_xy_ratio = float(self.cfg.get("under_xy_overlap_ratio", 0.30))
        save_som = bool(self.cfg.get("save_som_images", True))

        som_dir = Path(som_output_dir)
        edges: List[SpatialEdge] = []
        floor_z = (
            float(np.median(geom.points[geom.ground_mask, 2]))
            if np.any(geom.ground_mask)
            else 0.0
        )

        # 1) 物体 ↔ 墙体结构关系（against_wall / hanging_on）
        for obj in objects:
            best_wall_dist = float("inf")
            for wall in geom.walls:
                # 首先检查物体 AABB 是否落在墙体延伸包络内（带 0.25m 容差）
                if _aabb_surface_distance(obj.bbox_min, obj.bbox_max, wall.bbox_min, wall.bbox_max) > wall_dist_max + 0.15:
                    continue
                # 评估物体 8 个角点到墙平面的最小距离
                d_center = wall.distance_to_point(np.asarray(obj.centroid))
                half_proj = 0.5 * float(
                    np.dot(np.abs(np.asarray(wall.normal)), np.asarray(obj.extent))
                )
                d_surf = max(0.0, d_center - half_proj)
                if d_surf < best_wall_dist:
                    best_wall_dist = d_surf

            if best_wall_dist <= wall_dist_max:
                pred = "hanging_on" if (obj.bbox_min[2] - floor_z) > 0.45 else "against_wall"
                edges.append(
                    SpatialEdge(
                        subject_id=obj.node_id,
                        predicate=pred,
                        object_id=-1,
                        confidence=round(max(0.5, 1.0 - best_wall_dist / max(wall_dist_max, 1e-3)), 3),
                        source="geometry",
                        distance_m=round(best_wall_dist, 4),
                    )
                )

        # 2) 物体 ↔ 物体成对几何关系（仅对同房间内物体对建立关系，避免跨墙假边）
        for i, obj_a in enumerate(objects):
            area_a = max(1e-6, obj_a.extent[0] * obj_a.extent[1])
            vol_a = max(1e-6, obj_a.extent[0] * obj_a.extent[1] * obj_a.extent[2])
            for j, obj_b in enumerate(objects):
                if i == j or obj_a.room_id != obj_b.room_id:
                    continue

                xy_inter = _xy_overlap_area(
                    obj_a.bbox_min, obj_a.bbox_max, obj_b.bbox_min, obj_b.bbox_max
                )
                xy_ratio_a = xy_inter / area_a
                surf_dist = _aabb_surface_distance(
                    obj_a.bbox_min, obj_a.bbox_max, obj_b.bbox_min, obj_b.bbox_max
                )
                z_gap_on = abs(obj_a.bbox_min[2] - obj_b.bbox_max[2])

                candidate_edge: Optional[SpatialEdge] = None
                # a) 支撑关系 on_top_of（A 底面贴合 B 顶面且水平投影重叠）
                if z_gap_on <= support_z_gap and xy_ratio_a >= support_xy_ratio:
                    candidate_edge = SpatialEdge(
                        subject_id=obj_a.node_id,
                        predicate="on_top_of",
                        object_id=obj_b.node_id,
                        confidence=round(min(1.0, 0.65 + 0.35 * xy_ratio_a), 3),
                        source="geometry",
                        distance_m=round(z_gap_on, 4),
                    )
                # b) 包含关系 inside（A 体积大部分落于 B 内部，且 A 明显小于 B）
                elif (
                    vol_a < 0.8 * max(1e-6, obj_b.extent[0] * obj_b.extent[1] * obj_b.extent[2])
                    and (_aabb_3d_intersection_volume(obj_a.bbox_min, obj_a.bbox_max, obj_b.bbox_min, obj_b.bbox_max) / vol_a) >= inside_ratio
                ):
                    candidate_edge = SpatialEdge(
                        subject_id=obj_a.node_id,
                        predicate="inside",
                        object_id=obj_b.node_id,
                        confidence=0.85,
                        source="geometry",
                        distance_m=0.0,
                    )
                # c) 上下方关系 under（A 顶面位于 B 底面下方且水平重叠）
                elif (
                    obj_a.bbox_max[2] <= obj_b.bbox_min[2] + 0.05
                    and (obj_b.bbox_min[2] - obj_a.bbox_max[2]) <= 0.60
                    and xy_ratio_a >= under_xy_ratio
                ):
                    candidate_edge = SpatialEdge(
                        subject_id=obj_a.node_id,
                        predicate="under",
                        object_id=obj_b.node_id,
                        confidence=0.80,
                        source="geometry",
                        distance_m=round(max(0.0, obj_b.bbox_min[2] - obj_a.bbox_max[2]), 4),
                    )
                # d) 邻近关系 next_to（仅记录 i < j 无向对称关系的双向或单向表达；这里保留双向便于子图匹配）
                elif surf_dist <= near_dist_max:
                    # 若二者已经构成垂直支撑关系则不再重复标为 next_to
                    b_on_a = (
                        abs(obj_b.bbox_min[2] - obj_a.bbox_max[2]) <= support_z_gap
                        and (xy_inter / max(1e-6, obj_b.extent[0] * obj_b.extent[1])) >= support_xy_ratio
                    )
                    if not b_on_a:
                        candidate_edge = SpatialEdge(
                            subject_id=obj_a.node_id,
                            predicate="next_to",
                            object_id=obj_b.node_id,
                            confidence=round(max(0.5, 1.0 - surf_dist / max(near_dist_max, 1e-3)), 3),
                            source="geometry",
                            distance_m=round(surf_dist, 4),
                        )

                if candidate_edge is None:
                    continue

                # 阶段二：寻找最佳共视关键帧并生成 Set-of-Mark 标注图，供 VLM 确认
                covis_ids = sorted(
                    {v.frame_id for v in obj_a.top_views}
                    & {v.frame_id for v in obj_b.top_views}
                )
                if covis_ids:
                    best_fid = covis_ids[0]
                    candidate_edge.covisible_frame_id = best_fid
                    frame = frame_map.get(best_fid)
                    if frame is not None and (save_som or self.cfg.get("enable_vlm_relation_verify")):
                        som_res = self._render_som_covisible_image(obj_a, obj_b, frame, som_dir)
                        if som_res is not None:
                            som_path, som_rgb = som_res
                            candidate_edge.som_image_path = som_path
                            candidate_edge = self._verify_edge_with_vlm(
                                candidate_edge, obj_a, obj_b, som_rgb
                            )

                if candidate_edge.confidence > 0.0:
                    edges.append(candidate_edge)

        return edges

    def run(
        self,
        scene_id: str,
        geom: GeometryDecompositionResult,
        objects: List[ObjectNode],
        frame_map: Dict[int, FramePacket],
        som_output_dir: str,
    ) -> SceneGraph:
        """构建并返回完整层次化 `SceneGraph`。"""
        rooms = self.segment_rooms(geom, objects)
        edges = self.extract_spatial_relations(geom, objects, frame_map, som_output_dir)
        return SceneGraph(
            scene_id=scene_id,
            objects=objects,
            rooms=rooms,
            edges=edges,
            walls=geom.walls,
            metadata={
                "num_objects": len(objects),
                "num_rooms": len(rooms),
                "num_edges": len(edges),
                "num_walls": len(geom.walls),
            },
        )
