"""路线 A 专项量化评测：空间关系边 P/R/F1（3DSSG）与多模态指代定位 Acc@0.25/0.50（ScanRefer/Nr3D）。"""

from __future__ import annotations

from typing import Dict, Iterable, List, Sequence

import numpy as np

from semantic_map.datasets.base import ReferQuerySample
from semantic_map.offline.schema import SpatialEdge
from semantic_map.offline.stage5_retriever import MultimodalSceneGraphRetriever


def compute_bbox3d_iou(
    a_min: Sequence[float],
    a_max: Sequence[float],
    b_min: Sequence[float],
    b_max: Sequence[float],
) -> float:
    """计算两个轴对齐 3D 包围盒（AABB）的体积交并比 IoU。"""
    ix = max(0.0, min(a_max[0], b_max[0]) - max(a_min[0], b_min[0]))
    iy = max(0.0, min(a_max[1], b_max[1]) - max(a_min[1], b_min[1]))
    iz = max(0.0, min(a_max[2], b_max[2]) - max(a_min[2], b_min[2]))
    inter = ix * iy * iz
    vol_a = max(0.0, a_max[0] - a_min[0]) * max(0.0, a_max[1] - a_min[1]) * max(0.0, a_max[2] - a_min[2])
    vol_b = max(0.0, b_max[0] - b_min[0]) * max(0.0, b_max[1] - b_min[1]) * max(0.0, b_max[2] - b_min[2])
    union = vol_a + vol_b - inter
    return float(inter / union) if union > 1e-8 else 0.0


def compute_relation_metrics(
    pred_edges: Sequence[SpatialEdge],
    gt_edges: Sequence[Dict[str, object]],
    pred_to_gt_node: Dict[int, int],
) -> Dict[str, float]:
    """计算预测空间关系三元组 `(subject, predicate, object)` 相对真值的 Precision/Recall/F1。"""
    gt_set = {
        (
            int(e["subject_id"]),
            str(e["predicate"]).lower(),
            int(e["object_id"]),
        )
        for e in gt_edges
    }
    pred_set = set()
    for e in pred_edges:
        sub_gt = pred_to_gt_node.get(e.subject_id)
        if sub_gt is None:
            continue
        obj_gt = -1 if e.object_id == -1 else pred_to_gt_node.get(e.object_id)
        if obj_gt is None:
            continue
        pred_set.add((sub_gt, e.predicate.lower(), obj_gt))

    if not gt_set:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    tp = len(pred_set & gt_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gt_set)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
    }


def compute_referring_metrics(
    retriever: MultimodalSceneGraphRetriever,
    queries: Sequence[ReferQuerySample],
    iou_thresholds: Iterable[float] = (0.25, 0.50),
    top_k: int = 5,
) -> Dict[str, float]:
    """在 ScanRefer / Nr3D / 合成指代集上评测 `Acc@0.25`, `Acc@0.50`, `Recall@1`, `Recall@5`。"""
    if not queries:
        return {"num_queries": 0.0, "Recall@1": 0.0, f"Recall@{top_k}": 0.0}

    hits_at_1 = {tau: 0 for tau in iou_thresholds}
    hits_at_k = 0

    for q in queries:
        preds = retriever.query_spatial_referring(q.text, top_k=top_k)
        if not preds:
            continue

        def _is_match(res, tau: float) -> bool:
            # Multi3DRefer 支持单条查询对应多个合法 GT 框，命中任一即算匹配
            if q.gt_bboxes:
                return any(
                    compute_bbox3d_iou(res.bbox_min, res.bbox_max, bmin, bmax) >= tau
                    for bmin, bmax in q.gt_bboxes
                )
            if q.gt_bbox_min is not None and q.gt_bbox_max is not None:
                return compute_bbox3d_iou(
                    res.bbox_min, res.bbox_max, q.gt_bbox_min, q.gt_bbox_max
                ) >= tau
            return q.target_class is not None and res.category.lower() == q.target_class.lower()

        for tau in iou_thresholds:
            if _is_match(preds[0], tau):
                hits_at_1[tau] += 1

        if any(_is_match(p, min(iou_thresholds)) for p in preds[:top_k]):
            hits_at_k += 1

    n = float(len(queries))
    out: Dict[str, float] = {"num_queries": n}
    for tau in iou_thresholds:
        out[f"Acc@{int(tau * 100)}"] = round(hits_at_1[tau] / n, 4)
    out["Recall@1"] = round(hits_at_1[min(iou_thresholds)] / n, 4)
    out[f"Recall@{top_k}"] = round(hits_at_k / n, 4)
    return out
