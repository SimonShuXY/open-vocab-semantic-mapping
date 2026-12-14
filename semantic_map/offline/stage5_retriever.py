"""路线 A Stage A5：面向层次化 3D 场景图的多模态混合检索引擎。

上游输入：
- Stage A4 产出的 `SceneGraph`（或从磁盘 `scene_graph.json + node_embeddings.npz` 重载）
- `BaseFeatureExtractor`（CLIP/SigLIP + DINOv2）及可选 `LLMClient`

支持四类复杂多模态检索任务：
1. **开放词汇文本属性检索（`query_text`）**：融合视觉嵌入与富属性文本嵌入相似度；
2. **以图搜物（`query_image`）**：融合 CLIP 语义相似度与 DINOv2 细粒度外观相似度；
3. **复杂空间指代子图检索（`query_spatial_referring`）**：解析 `(target, predicate, anchor)`
   三元组并在 `SceneGraph.edges` 上做图匹配加权排序（如 `"the monitor on top of the desk"`）；
4. **跨房间与功能意图检索（`query_room_and_affordance`）**：结合房间功能节点过滤与物体
   `affordance` 语义匹配（如 `"in the office, something for sitting"`）。
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

import numpy as np

from semantic_map.offline.schema import ObjectNode, RetrievalResult, SceneGraph
from semantic_map.perception.feature_extractor import BaseFeatureExtractor


# 空间指代解析规则（按短语长度优先匹配，支持英文与常见中文空间介词）
SPATIAL_PATTERNS: List[Tuple[str, str]] = [
    (r"\bon\s+top\s+of\b", "on_top_of"),
    (r"\bresting\s+on\b|\bstanding\s+on\b|\bsitting\s+on\b|\bon\b", "on_top_of"),
    (r"\bnext\s+to\b|\bbeside\b|\bnear\b|\bclose\s+to\b|\bby\b", "next_to"),
    (r"\bagainst\s+(?:the\s+)?wall\b|\bon\s+(?:the\s+)?wall\b|\bhanging\s+on\s+(?:the\s+)?wall\b", "wall_attach"),
    (r"\binside\b|\bwithin\b", "inside"),
    (r"\bunder\b|\bunderneath\b|\bbelow\b", "under"),
    (r"上面|上方|顶上", "on_top_of"),
    (r"旁边|附近|紧挨", "next_to"),
    (r"靠墙|墙上|贴墙", "wall_attach"),
    (r"里面|内部", "inside"),
    (r"下面|下方", "under"),
]


def parse_spatial_referring_query(
    query: str,
) -> Tuple[str, Optional[str], Optional[str]]:
    """将自然语言空间指代句子解析为 `(target_phrase, relation_predicate, anchor_phrase)`。"""
    text = query.strip().lower()
    for pattern, predicate in SPATIAL_PATTERNS:
        match = re.search(pattern, text)
        if match:
            target_part = text[: match.start()].strip(" ,.")
            anchor_part = text[match.end() :].strip(" ,.")
            if predicate == "wall_attach":
                return (target_part or text), "wall_attach", None
            if target_part and anchor_part:
                return target_part, predicate, anchor_part
    return text, None, None


class MultimodalSceneGraphRetriever:
    """Stage A5 多模态混合检索引擎。"""

    def __init__(
        self,
        scene_graph: SceneGraph,
        feature_extractor: BaseFeatureExtractor,
        cfg: Optional[Dict[str, object]] = None,
    ) -> None:
        self.sg = scene_graph
        self.fe = feature_extractor
        self.cfg = cfg or {}
        self.visual_weight = float(self.cfg.get("visual_weight", 0.55))

    def _text_similarity_to_node(self, query_text: str, node: ObjectNode) -> float:
        """计算查询文本与单个物体节点的视觉+文本+关键词混合相关性得分。"""
        q_emb = self.fe.encode_text_clip(query_text)
        vis_sim = (
            float(np.dot(q_emb, node.clip_visual_emb))
            if node.clip_visual_emb is not None
            else 0.0
        )
        txt_sim = (
            float(np.dot(q_emb, node.clip_text_emb))
            if node.clip_text_emb is not None
            else 0.0
        )
        score = self.visual_weight * vis_sim + (1.0 - self.visual_weight) * txt_sim

        # 精确类别词命中加分（稳固开放词汇检索中的核心名词区分度）
        q_low = query_text.lower()
        if node.category.lower() in q_low:
            score += 0.35
        if node.color_desc and node.color_desc.lower() in q_low:
            score += 0.10
        return float(score)

    def _to_result(self, node: ObjectNode, score: float, reason: str) -> RetrievalResult:
        return RetrievalResult(
            node_id=node.node_id,
            category=node.category,
            score=round(float(score), 4),
            room_id=node.room_id,
            centroid=list(node.centroid),
            bbox_min=list(node.bbox_min),
            bbox_max=list(node.bbox_max),
            caption=node.caption,
            reason=reason,
        )

    def query_text(self, text: str, top_k: int = 5) -> List[RetrievalResult]:
        """模式 1：开放词汇文本与属性混合检索。"""
        scored = [
            self._to_result(
                node,
                self._text_similarity_to_node(text, node),
                reason="hybrid_clip_visual_and_caption_match",
            )
            for node in self.sg.objects
        ]
        scored.sort(key=lambda r: r.score, reverse=True)
        return scored[:top_k]

    def query_image(self, image_rgb: np.ndarray, top_k: int = 5) -> List[RetrievalResult]:
        """模式 2：以图搜物（融合 CLIP 语义特征与 DINOv2 细粒度外观特征）。"""
        q_clip = self.fe.encode_image_clip(image_rgb)
        q_dino = self.fe.encode_image_dino(image_rgb)

        results: List[RetrievalResult] = []
        for node in self.sg.objects:
            c_sim = (
                float(np.dot(q_clip, node.clip_visual_emb))
                if node.clip_visual_emb is not None
                else 0.0
            )
            d_sim = (
                float(np.dot(q_dino, node.dino_visual_emb))
                if node.dino_visual_emb is not None
                else 0.0
            )
            score = 0.5 * c_sim + 0.5 * d_sim
            results.append(
                self._to_result(
                    node,
                    score,
                    reason=f"image_to_3d(clip={c_sim:.3f}, dino={d_sim:.3f})",
                )
            )
        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def query_spatial_referring(
        self, instruction: str, top_k: int = 5
    ) -> List[RetrievalResult]:
        """模式 3：复杂空间指代子图检索（如 `'the monitor on top of the desk'`）。"""
        target_phrase, predicate, anchor_phrase = parse_spatial_referring_query(instruction)
        if predicate is None:
            return self.query_text(instruction, top_k=top_k)

        # 预构建主语出边索引，加速子图结构打分
        out_edges: Dict[int, list] = {}
        for edge in self.sg.edges:
            out_edges.setdefault(edge.subject_id, []).append(edge)

        results: List[RetrievalResult] = []
        for node in self.sg.objects:
            base_score = self._text_similarity_to_node(target_phrase, node)
            rel_bonus = 0.0
            matched_reason = f"target_only({target_phrase})"

            for edge in out_edges.get(node.node_id, []):
                if predicate == "wall_attach" and edge.predicate in (
                    "against_wall",
                    "hanging_on",
                ):
                    bonus = 0.50 * edge.confidence
                    if bonus > rel_bonus:
                        rel_bonus = bonus
                        matched_reason = f"matched_edge({node.category} {edge.predicate} wall)"
                elif edge.predicate == predicate and anchor_phrase:
                    anchor_node = self.sg.get_object(edge.object_id)
                    if anchor_node is None:
                        continue
                    anchor_score = self._text_similarity_to_node(anchor_phrase, anchor_node)
                    bonus = 0.55 * edge.confidence * max(0.0, anchor_score)
                    if bonus > rel_bonus:
                        rel_bonus = bonus
                        matched_reason = (
                            f"matched_subgraph({node.category} --[{edge.predicate}]--> "
                            f"{anchor_node.category}#{anchor_node.node_id})"
                        )

            results.append(
                self._to_result(node, base_score + rel_bonus, reason=matched_reason)
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]

    def query_room_and_affordance(
        self, room_hint: Optional[str], intent_text: str, top_k: int = 5
    ) -> List[RetrievalResult]:
        """模式 4：跨房间层次过滤 + 功能意图（Affordance）检索。"""
        room_scores: Dict[int, float] = {}
        if room_hint:
            r_emb = self.fe.encode_text_clip(room_hint)
            for room in self.sg.rooms:
                sim = (
                    float(np.dot(r_emb, room.room_text_emb))
                    if room.room_text_emb is not None
                    else 0.0
                )
                if room.room_type.lower() in room_hint.lower():
                    sim += 0.50
                room_scores[room.room_id] = sim

        intent_emb = self.fe.encode_text_clip(intent_text)
        results: List[RetrievalResult] = []
        for node in self.sg.objects:
            # 重点比对物体功能用途（affordance）与完整属性描述，避免被意图中的参照名词干扰
            aff_emb = self.fe.encode_text_clip(node.affordance or node.category)
            aff_sim = float(np.dot(intent_emb, aff_emb))
            txt_sim = (
                float(np.dot(intent_emb, node.clip_text_emb))
                if node.clip_text_emb is not None
                else 0.0
            )
            aff_score = 0.70 * aff_sim + 0.30 * txt_sim
            r_bonus = 0.45 * room_scores.get(node.room_id, 0.0) if room_hint else 0.0
            room_obj = self.sg.get_room(node.room_id)
            r_label = room_obj.room_type if room_obj else "unknown_room"
            results.append(
                self._to_result(
                    node,
                    aff_score + r_bonus,
                    reason=f"room={r_label}(bonus={r_bonus:.2f}), affordance='{node.affordance}'",
                )
            )

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]
