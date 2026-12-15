"""路线 A 端到端离线语义建图开发流水线编排器（支持分阶段缓存与断点续跑）。

设计亮点：
- 严格按照 Stage A1 → A2 → A3 → A4 → A5 顺序执行并记录各阶段耗时；
- 每个阶段完成后自动落盘标准化中间产物，支持 `--from-stage` / `--to-stage` 跳阶段迭代
  （例如在 Colab/4090 上调优 Stage A4 房间与空间关系阈值时，无需重复跑沉重的 Stage A2 分割！）；
- 输出 `pipeline_summary.json` 汇总各阶段耗时、点数、超点数、物体节点数、房间数与关系边数。
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from semantic_map.datasets import BaseDatasetAdapter, create_dataset_adapter
from semantic_map.datasets.base import FramePacket, GlobalScenePacket
from semantic_map.offline.schema import (
    GeometryDecompositionResult,
    ObjectNode,
    SceneGraph,
    ViewObservation,
)
from semantic_map.offline.stage1_geometry import GeometryDecomposer
from semantic_map.offline.stage2_visibility import MultiViewObjectClusterer
from semantic_map.offline.stage3_node_enrichment import ObjectNodeEnricher
from semantic_map.offline.stage4_scene_graph import SceneGraphBuilder
from semantic_map.offline.stage5_retriever import MultimodalSceneGraphRetriever
from semantic_map.offline.visualizer import (
    export_bev_scene_graph_png,
    export_interactive_3d_html,
    export_object_gallery_png,
)
from semantic_map.perception.feature_extractor import (
    BaseFeatureExtractor,
    create_feature_extractor,
)
from semantic_map.perception.open_vocab_2d import (
    BaseOpenVocabSegmenter,
    create_open_vocab_segmenter,
)


STAGE_ORDER: List[str] = [
    "stage1_geometry",
    "stage2_visibility",
    "stage3_enrichment",
    "stage4_scene_graph",
    "stage5_retrieval",
]


def _save_stage2_cache(
    cache_dir: Path,
    objects: List[ObjectNode],
    candidate_views: Dict[int, List[ViewObservation]],
) -> None:
    """将 Stage A2 物体节点与候选视角缓存至 JSON，便于后续直接从 Stage A3 续跑。"""
    payload = {
        "objects": [
            {
                "node_id": o.node_id,
                "category": o.category,
                "confidence": o.confidence,
                "point_indices": o.point_indices,
                "superpoint_ids": o.superpoint_ids,
                "bbox_min": o.bbox_min,
                "bbox_max": o.bbox_max,
                "centroid": o.centroid,
                "extent": o.extent,
                "observed_frame_ids": o.observed_frame_ids,
            }
            for o in objects
        ],
        "candidate_views": {
            str(nid): [asdict(v) for v in vlist]
            for nid, vlist in candidate_views.items()
        },
    }
    (cache_dir / "stage2_objects.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def _load_stage2_cache(
    cache_dir: Path,
) -> Tuple[List[ObjectNode], Dict[int, List[ViewObservation]]]:
    """从 `stage2_objects.json` 恢复 Stage A2 物体节点与候选视角表。"""
    payload = json.loads((cache_dir / "stage2_objects.json").read_text(encoding="utf-8"))
    objects = [ObjectNode(**raw) for raw in payload["objects"]]
    candidate_views = {
        int(nid): [ViewObservation(**v) for v in vlist]
        for nid, vlist in payload["candidate_views"].items()
    }
    return objects, candidate_views


class OfflineSceneGraphPipeline:
    """路线 A 五阶段端到端离线语义建图与场景图构建编排器。"""

    def __init__(
        self,
        cfg: Dict[str, object],
        dataset: Optional[BaseDatasetAdapter] = None,
        segmenter: Optional[BaseOpenVocabSegmenter] = None,
        feature_extractor: Optional[BaseFeatureExtractor] = None,
        vlm_client=None,
    ) -> None:
        self.cfg = cfg
        self.dataset = dataset or create_dataset_adapter(cfg.get("dataset", {}))
        self._segmenter = segmenter
        self._feature_extractor = feature_extractor
        self._vlm_client = vlm_client

        exp_cfg = cfg.get("experiment", {})
        self.output_dir = Path(str(exp_cfg.get("output_dir", "./outputs/track_a")))
        self.cache_dir = self.output_dir / "cache"
        self.use_cache = bool(exp_cfg.get("use_cache", True))
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def segmenter(self) -> BaseOpenVocabSegmenter:
        if self._segmenter is None:
            self._segmenter = create_open_vocab_segmenter(self.cfg.get("perception", {}))
        return self._segmenter

    @property
    def feature_extractor(self) -> BaseFeatureExtractor:
        if self._feature_extractor is None:
            self._feature_extractor = create_feature_extractor(
                self.cfg.get("perception", {})
            )
        return self._feature_extractor

    def _get_vlm_client(self):
        if self._vlm_client is not None:
            return self._vlm_client
        s3 = self.cfg.get("stage3_enrichment", {})
        s4 = self.cfg.get("stage4_scene_graph", {})
        if bool(s3.get("enable_vlm", False)) or bool(
            s4.get("enable_vlm_relation_verify", False)
        ):
            from semantic_map.query.llm_client import VLMClient

            self._vlm_client = VLMClient(
                base_url=str(s3.get("vlm_base_url", "http://localhost:11434/v1/")),
                api_key=str(s3.get("vlm_api_key", "ollama")),
                vlm_model=str(s3.get("vlm_model", "qwen2.5vl:7b")),
            )
        return self._vlm_client

    def run(
        self,
        from_stage: str = "stage1_geometry",
        to_stage: str = "stage5_retrieval",
    ) -> Tuple[Optional[SceneGraph], Optional[MultimodalSceneGraphRetriever], Dict[str, object]]:
        """执行指定区间内的建图流水线阶段，返回 `(scene_graph, retriever, summary)`。"""
        if from_stage not in STAGE_ORDER or to_stage not in STAGE_ORDER:
            raise ValueError(f"阶段名必须是 {STAGE_ORDER} 之一")
        start_idx = STAGE_ORDER.index(from_stage)
        end_idx = STAGE_ORDER.index(to_stage)
        if start_idx > end_idx:
            raise ValueError(f"from_stage ({from_stage}) 不能晚于 to_stage ({to_stage})")

        timings: Dict[str, float] = {}
        scene: Optional[GlobalScenePacket] = None
        geom: Optional[GeometryDecompositionResult] = None
        frames_list: List[FramePacket] = []
        frame_map: Dict[int, FramePacket] = {}
        objects: List[ObjectNode] = []
        candidate_views: Dict[int, List[ViewObservation]] = {}
        scene_graph: Optional[SceneGraph] = None
        retriever: Optional[MultimodalSceneGraphRetriever] = None

        def _ensure_frames() -> None:
            nonlocal frames_list, frame_map
            if not frames_list:
                frames_list = list(self.dataset.iter_frames())
                frame_map = {f.frame_id: f for f in frames_list}

        # -------------------- Stage A1：全局几何分解与超点 --------------------
        if start_idx <= 0 <= end_idx:
            t0 = time.time()
            s1_cache = self.cache_dir / "stage1_geometry.npz"
            if self.use_cache and start_idx > 0 and s1_cache.is_file():
                geom = GeometryDecompositionResult.load(str(self.cache_dir))
            else:
                scene = self.dataset.load_global_scene()
                decomposer = GeometryDecomposer(self.cfg.get("stage1_geometry", {}))
                geom = decomposer.run(scene)
                geom.save(str(self.cache_dir))
            timings["stage1_geometry"] = round(time.time() - t0, 4)
            print(
                f"[TrackA][Stage1] 点数={len(geom.points)}, 地面={int(geom.ground_mask.sum())}, "
                f"墙面数={len(geom.walls)}, 超点数={len(set(geom.superpoint_ids.tolist()) - {-1})}, "
                f"耗时={timings['stage1_geometry']}s"
            )
        elif (self.cache_dir / "stage1_geometry.npz").is_file():
            geom = GeometryDecompositionResult.load(str(self.cache_dir))

        # -------------------- Stage A2：Z-Buffer 可见性投影与物体节点聚类 --------------------
        if start_idx <= 1 <= end_idx:
            if geom is None:
                raise RuntimeError("运行 Stage A2 需要先完成 Stage A1 或存在 stage1_geometry.npz 缓存")
            t0 = time.time()
            _ensure_frames()
            clusterer = MultiViewObjectClusterer(self.cfg.get("stage2_visibility", {}))
            objects, candidate_views = clusterer.run(geom, frames_list, self.segmenter)
            _save_stage2_cache(self.cache_dir, objects, candidate_views)
            timings["stage2_visibility"] = round(time.time() - t0, 4)
            print(
                f"[TrackA][Stage2] 关键帧={len(frames_list)}, 判定 3D 物体节点数={len(objects)}, "
                f"耗时={timings['stage2_visibility']}s"
            )
        elif start_idx > 1 and (self.cache_dir / "stage2_objects.json").is_file():
            objects, candidate_views = _load_stage2_cache(self.cache_dir)

        # -------------------- Stage A3：Top-K 视角优选与多模态节点富化 --------------------
        if start_idx <= 2 <= end_idx:
            t0 = time.time()
            _ensure_frames()
            enricher = ObjectNodeEnricher(
                cfg=self.cfg.get("stage3_enrichment", {}),
                feature_extractor=self.feature_extractor,
                vlm_client=self._get_vlm_client(),
            )
            objects = enricher.run(
                objects=objects,
                candidate_views=candidate_views,
                frame_map=frame_map,
                views_output_dir=str(self.output_dir / "views"),
            )
            # 暂存阶段三富化后的场景图草稿（尚未包含房间与空间关系）
            SceneGraph(scene_id=self.dataset.scene_id, objects=objects).save(
                str(self.cache_dir / "stage3_enriched")
            )
            timings["stage3_enrichment"] = round(time.time() - t0, 4)
            print(
                f"[TrackA][Stage3] 富化节点数={len(objects)}, 耗时={timings['stage3_enrichment']}s"
            )
        elif start_idx > 2 and (self.cache_dir / "stage3_enriched" / "scene_graph.json").is_file():
            objects = SceneGraph.load(str(self.cache_dir / "stage3_enriched")).objects

        # -------------------- Stage A4：房间切分与两阶段空间关系确认 --------------------
        if start_idx <= 3 <= end_idx:
            if geom is None:
                raise RuntimeError("运行 Stage A4 需要 Stage A1 几何结果缓存")
            t0 = time.time()
            _ensure_frames()
            builder = SceneGraphBuilder(
                cfg=self.cfg.get("stage4_scene_graph", {}),
                feature_extractor=self.feature_extractor,
                vlm_client=self._get_vlm_client(),
            )
            scene_graph = builder.run(
                scene_id=self.dataset.scene_id,
                geom=geom,
                objects=objects,
                frame_map=frame_map,
                som_output_dir=str(self.output_dir / "som_relations"),
            )
            sg_path, emb_path = scene_graph.save(str(self.output_dir))
            # 自动导出无头可视化产物（BEV 俯视图、代表视角画廊、可选 Plotly 3D HTML），便于 Colab 直接预览
            export_bev_scene_graph_png(
                geom, scene_graph, str(self.output_dir / "scene_graph_bev.png")
            )
            export_object_gallery_png(
                scene_graph, str(self.output_dir / "object_gallery.png")
            )
            export_interactive_3d_html(
                geom, scene_graph, str(self.output_dir / "scene_graph_3d.html")
            )
            timings["stage4_scene_graph"] = round(time.time() - t0, 4)
            print(
                f"[TrackA][Stage4] 房间数={len(scene_graph.rooms)}, 物体数={len(scene_graph.objects)}, "
                f"空间关系边={len(scene_graph.edges)} -> 已保存至 {sg_path}, {emb_path}"
            )
        elif (self.output_dir / "scene_graph.json").is_file():
            scene_graph = SceneGraph.load(str(self.output_dir))

        # -------------------- Stage A5：初始化多模态检索引擎 --------------------
        if start_idx <= 4 <= end_idx:
            if scene_graph is None:
                raise RuntimeError("运行 Stage A5 需要已完成 Stage A4 并存在 scene_graph.json")
            t0 = time.time()
            retriever = MultimodalSceneGraphRetriever(
                scene_graph=scene_graph,
                feature_extractor=self.feature_extractor,
                cfg=self.cfg.get("stage5_retrieval", {}),
            )
            timings["stage5_retrieval"] = round(time.time() - t0, 4)

        summary = {
            "scene_id": self.dataset.scene_id,
            "from_stage": from_stage,
            "to_stage": to_stage,
            "output_dir": str(self.output_dir),
            "timings_sec": timings,
            "counts": {
                "points": int(len(geom.points)) if geom is not None else 0,
                "walls": len(geom.walls) if geom is not None else 0,
                "objects": len(scene_graph.objects) if scene_graph is not None else len(objects),
                "rooms": len(scene_graph.rooms) if scene_graph is not None else 0,
                "edges": len(scene_graph.edges) if scene_graph is not None else 0,
            },
        }
        (self.output_dir / "pipeline_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        return scene_graph, retriever, summary
