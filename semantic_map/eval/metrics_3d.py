"""3D 语义与实例建图核心量化指标（3D mIoU / mAcc / AP@25 / AP@50 / 实例粘连率与分裂率）。

同时服务路线 A（离线全局点云）与路线 B（在线单帧点云）的横向对比评测。
"""

from __future__ import annotations

from typing import Dict, Iterable, Tuple

import numpy as np


def compute_3d_semantic_metrics(
    pred_labels: np.ndarray,
    gt_labels: np.ndarray,
    ignore_label: int = 0,
) -> Dict[str, object]:
    """计算点级 3D mIoU、mAcc 以及每个真值类别的 IoU。"""
    if pred_labels.shape != gt_labels.shape:
        raise ValueError(f"预测与真值标签形状不一致: {pred_labels.shape} vs {gt_labels.shape}")

    valid = gt_labels != ignore_label
    pred_v = pred_labels[valid]
    gt_v = gt_labels[valid]
    classes = [int(c) for c in np.unique(gt_v)]
    if not classes:
        return {"mIoU": 0.0, "mAcc": 0.0, "per_class_iou": {}}

    per_class_iou: Dict[int, float] = {}
    accs = []
    for cls_id in classes:
        p_m = pred_v == cls_id
        g_m = gt_v == cls_id
        inter = int(np.count_nonzero(p_m & g_m))
        union = int(np.count_nonzero(p_m | g_m))
        gt_cnt = int(np.count_nonzero(g_m))
        per_class_iou[cls_id] = float(inter / union) if union > 0 else 0.0
        accs.append(float(inter / gt_cnt) if gt_cnt > 0 else 0.0)

    return {
        "mIoU": round(float(np.mean(list(per_class_iou.values()))), 4),
        "mAcc": round(float(np.mean(accs)), 4),
        "per_class_iou": {k: round(v, 4) for k, v in per_class_iou.items()},
    }


def compute_3d_instance_metrics(
    pred_inst_ids: np.ndarray,
    gt_inst_ids: np.ndarray,
    iou_thresholds: Iterable[float] = (0.25, 0.50),
    background_id: int = 0,
    overlap_trigger: float = 0.20,
) -> Dict[str, float]:
    """计算类无关 3D 实例分割 Precision/Recall/F1（近似 AP@tau）以及粘连率与分裂率。

    指标定义：
    - **实例粘连率（merge_rate）**：单个预测实例显著覆盖 $\\ge 2$ 个真值实例（覆盖率 $\\ge 0.2$）的比例；
    - **实例分裂率（split_rate）**：单个真值实例被 $\\ge 2$ 个预测实例显著切割的比例。
    """
    pred_ids = [int(i) for i in np.unique(pred_inst_ids) if i != background_id and i >= 0]
    gt_ids = [int(i) for i in np.unique(gt_inst_ids) if i != background_id and i >= 0]

    results: Dict[str, float] = {
        "num_pred_instances": float(len(pred_ids)),
        "num_gt_instances": float(len(gt_ids)),
    }
    if not gt_ids or not pred_ids:
        for tau in iou_thresholds:
            results[f"AP@{int(tau * 100)}"] = 0.0
        results["merge_rate"] = 0.0
        results["split_rate"] = 0.0
        return results

    # 计算预测实例 × 真值实例的 IoU 与覆盖率矩阵
    n_p, n_g = len(pred_ids), len(gt_ids)
    iou_mat = np.zeros((n_p, n_g), dtype=np.float64)
    gt_cover_by_pred = np.zeros((n_p, n_g), dtype=np.float64)

    pred_masks = [pred_inst_ids == pid for pid in pred_ids]
    gt_masks = [gt_inst_ids == gid for gid in gt_ids]
    gt_sizes = [max(1, int(m.sum())) for m in gt_masks]

    for i, pm in enumerate(pred_masks):
        for j, gm in enumerate(gt_masks):
            inter = int(np.count_nonzero(pm & gm))
            if inter == 0:
                continue
            union = int(np.count_nonzero(pm | gm))
            iou_mat[i, j] = inter / max(1, union)
            gt_cover_by_pred[i, j] = inter / gt_sizes[j]

    for tau in iou_thresholds:
        # 贪心一对一匹配计算各阈值下的匹配精度（F1/AP 代理）
        matched_gt = set()
        tp = 0
        for i in range(n_p):
            best_j = int(np.argmax(iou_mat[i]))
            if iou_mat[i, best_j] >= tau and best_j not in matched_gt:
                matched_gt.add(best_j)
                tp += 1
        prec = tp / n_p
        rec = tp / n_g
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        results[f"AP@{int(tau * 100)}"] = round(float(f1), 4)

    # 粘连率：单个预测实例覆盖 >= 2 个 GT 实例
    merged_preds = sum(
        1 for i in range(n_p) if int(np.count_nonzero(gt_cover_by_pred[i] >= overlap_trigger)) >= 2
    )
    # 分裂率：单个 GT 实例被 >= 2 个预测实例覆盖
    split_gts = sum(
        1 for j in range(n_g) if int(np.count_nonzero(gt_cover_by_pred[:, j] >= overlap_trigger)) >= 2
    )
    results["merge_rate"] = round(float(merged_preds / n_p), 4)
    results["split_rate"] = round(float(split_gts / n_g), 4)
    return results
