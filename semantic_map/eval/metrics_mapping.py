"""三维语义建图与实例防粘连量化评测模块。

核心量化指标（适用于路线 A 与路线 B 的横向消融对比）：
1. **3D 语义分割精度**：`mIoU`、`mAcc`、各类别 `per_class_iou`；
2. **3D 实例精度**：`AP@25`、`AP@50`（按点级类别一致 IoU 统计精度）；
3. **路线 B 核心防粘连专项指标**：
   - **实例粘连率（`merge_rate` / Under-segmentation Rate）**：被同一个预测实例同时覆盖
     （覆盖度 ≥ 0.25）的真值实例占全部真值实例的比例（越低越好，理想值 0.0）；
   - **实例分裂率（`split_rate` / Over-segmentation Rate）**：被两个及以上预测实例拆散
     （各自覆盖度 ≥ 0.20）的真值实例占全部真值实例的比例（越低越好，理想值 0.0）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Sequence, Tuple

import numpy as np
from scipy.spatial import cKDTree

from semantic_map.datasets.base import EvaluationGroundTruth


@dataclass
class MappingEvalReport:
    """三维语义建图与防粘连实例评测结果报告。"""

    miou: float
    macc: float
    per_class_iou: Dict[int, float] = field(default_factory=dict)
    ap_25: float = 0.0
    ap_50: float = 0.0
    merge_rate: float = 0.0
    split_rate: float = 0.0
    num_gt_instances: int = 0
    num_pred_instances: int = 0
    matched_gt_25: int = 0
    matched_gt_50: int = 0
    coverage_ratio: float = 0.0  # GT 点在 max_nn_dist 内被预测点云覆盖的比例

    def to_dict(self) -> Dict[str, object]:
        return asdict(self)


def _compute_instance_ap(
    gt_inst_ids: np.ndarray,
    gt_sem: np.ndarray,
    pred_inst_ids: np.ndarray,
    pred_sem: np.ndarray,
    iou_thresh: float,
) -> Tuple[float, int]:
    """基于点级类别一致 IoU 计算简化 3D 实例平均精度（AP@thresh）与命中 GT 数。"""
    unique_gt = [int(i) for i in np.unique(gt_inst_ids) if int(i) > 0]
    unique_pred = [int(i) for i in np.unique(pred_inst_ids) if int(i) > 0]
    if not unique_gt or not unique_pred:
        return 0.0, 0

    gt_masks = {gid: (gt_inst_ids == gid) for gid in unique_gt}
    gt_cls = {gid: int(np.bincount(gt_sem[m]).argmax()) for gid, m in gt_masks.items()}

    # 按预测实例点数降序排序作为置信度近似排序计算 PR 曲线面积
    pred_records = []
    for pid in unique_pred:
        pm = pred_inst_ids == pid
        pcls = int(np.bincount(pred_sem[pm]).argmax())
        pred_records.append((int(pm.sum()), pid, pm, pcls))
    pred_records.sort(key=lambda x: x[0], reverse=True)

    matched_gt = set()
    tps = []
    fps = []

    for _, _, pm, pcls in pred_records:
        best_iou = 0.0
        best_gid = None
        for gid in unique_gt:
            if gid in matched_gt or gt_cls[gid] != pcls:
                continue
            gm = gt_masks[gid]
            inter = int(np.count_nonzero(pm & gm))
            if inter == 0:
                continue
            union = int(np.count_nonzero(pm | gm))
            iou = float(inter) / float(union)
            if iou > best_iou:
                best_iou = iou
                best_gid = gid

        if best_gid is not None and best_iou >= iou_thresh:
            matched_gt.add(best_gid)
            tps.append(1.0)
            fps.append(0.0)
        else:
            tps.append(0.0)
            fps.append(1.0)

    tp_cum = np.cumsum(tps)
    fp_cum = np.cumsum(fps)
    recalls = tp_cum / float(len(unique_gt))
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-8)

    # 单调包络积分计算 AP
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(mpre.size - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[change + 1] - mrec[change]) * mpre[change + 1]))
    return ap, len(matched_gt)


def evaluate_semantic_and_instance_map(
    pred_points: np.ndarray,
    pred_semantics: np.ndarray,
    pred_instances: np.ndarray,
    gt: EvaluationGroundTruth,
    max_nn_dist: float = 0.15,
    ignore_labels: Sequence[int] = (0,),
) -> MappingEvalReport:
    """将在线/离线建图输出对齐到 GT 点云，输出完整的 3D 语义、实例与防粘连评测报告。

    Args:
        pred_points: (M, 3) 建图输出点云坐标。
        pred_semantics: (M,) 建图输出语义标签。
        pred_instances: (M,) 建图输出实例 ID（0 表示背景/非实例）。
        gt: 场景真值点云与语义/实例标注。
        max_nn_dist: 最近邻对齐允许的最大欧氏距离（米），超出则记为背景 0（未重建）。
        ignore_labels: 计算 mIoU 时跳过的标签值（默认跳过 0 背景）。

    Returns:
        `MappingEvalReport` 量化报告对象。
    """
    n_gt = gt.gt_points.shape[0]
    if n_gt == 0 or pred_points.shape[0] == 0:
        return MappingEvalReport(miou=0.0, macc=0.0)

    # 1) KDTree 最近邻对齐预测点云至真值点云坐标网格
    tree = cKDTree(pred_points)
    dists, nn_idxs = tree.query(gt.gt_points, k=1)
    covered = dists <= max_nn_dist
    coverage_ratio = float(np.mean(covered))

    aligned_sem = np.zeros(n_gt, dtype=np.int32)
    aligned_inst = np.zeros(n_gt, dtype=np.int32)
    aligned_sem[covered] = pred_semantics[nn_idxs[covered]]
    aligned_inst[covered] = pred_instances[nn_idxs[covered]]

    # 2) 计算 3D mIoU 与 mAcc（遵循 ScanNet 标准协议：排除 GT 属于 ignore_labels 的未标注/词表外点）
    ignore_set = {int(v) for v in ignore_labels}
    if ignore_set:
        valid_sem_mask = ~np.isin(gt.gt_semantic_labels, list(ignore_set))
    else:
        valid_sem_mask = np.ones(n_gt, dtype=bool)

    per_class_iou: Dict[int, float] = {}
    accs = []
    for cid in np.unique(gt.gt_semantic_labels):
        c_int = int(cid)
        if c_int in ignore_set:
            continue
        gt_m = (gt.gt_semantic_labels == c_int) & valid_sem_mask
        pred_m = (aligned_sem == c_int) & valid_sem_mask
        inter = int(np.count_nonzero(gt_m & pred_m))
        union = int(np.count_nonzero(gt_m | pred_m))
        if union > 0:
            per_class_iou[c_int] = round(float(inter) / float(union), 4)
        if int(gt_m.sum()) > 0:
            accs.append(float(inter) / float(gt_m.sum()))

    miou = float(np.mean(list(per_class_iou.values()))) if per_class_iou else 0.0
    macc = float(np.mean(accs)) if accs else 0.0

    # 3) 计算 3D 实例 AP@25 / AP@50
    unique_gt_inst = [int(i) for i in np.unique(gt.gt_instance_labels) if int(i) > 0]
    unique_pred_inst = [int(i) for i in np.unique(aligned_inst) if int(i) > 0]

    ap_25, matched_25 = _compute_instance_ap(
        gt.gt_instance_labels, gt.gt_semantic_labels, aligned_inst, aligned_sem, 0.25
    )
    ap_50, matched_50 = _compute_instance_ap(
        gt.gt_instance_labels, gt.gt_semantic_labels, aligned_inst, aligned_sem, 0.50
    )

    # 4) 计算核心防粘连专项指标：实例粘连率（Merge Rate）与实例分裂率（Split Rate）
    merged_gt_ids = set()
    split_gt_ids = set()

    if unique_gt_inst and unique_pred_inst:
        gt_masks = {gid: (gt.gt_instance_labels == gid) for gid in unique_gt_inst}
        pred_masks = {pid: (aligned_inst == pid) for pid in unique_pred_inst}

        # 粘连率：若某预测实例同时覆盖 ≥2 个 GT 实例（对每个 GT 的覆盖度 ≥ 0.25）
        for pid, pm in pred_masks.items():
            covered_gts = [
                gid
                for gid, gm in gt_masks.items()
                if float(np.count_nonzero(pm & gm)) / float(max(1, int(gm.sum()))) >= 0.25
            ]
            if len(covered_gts) >= 2:
                merged_gt_ids.update(covered_gts)

        # 分裂率：若某 GT 实例被 ≥2 个不同预测实例拆散（各预测实例覆盖该 GT 均 ≥ 0.20）
        for gid, gm in gt_masks.items():
            g_cnt = float(max(1, int(gm.sum())))
            splitting_preds = [
                pid
                for pid, pm in pred_masks.items()
                if float(np.count_nonzero(pm & gm)) / g_cnt >= 0.20
            ]
            if len(splitting_preds) >= 2:
                split_gt_ids.add(gid)

    n_gt_inst = len(unique_gt_inst)
    merge_rate = float(len(merged_gt_ids)) / float(n_gt_inst) if n_gt_inst > 0 else 0.0
    split_rate = float(len(split_gt_ids)) / float(n_gt_inst) if n_gt_inst > 0 else 0.0

    return MappingEvalReport(
        miou=round(miou, 4),
        macc=round(macc, 4),
        per_class_iou=per_class_iou,
        ap_25=round(ap_25, 4),
        ap_50=round(ap_50, 4),
        merge_rate=round(merge_rate, 4),
        split_rate=round(split_rate, 4),
        num_gt_instances=n_gt_inst,
        num_pred_instances=len(unique_pred_inst),
        matched_gt_25=matched_25,
        matched_gt_50=matched_50,
        coverage_ratio=round(coverage_ratio, 4),
    )
