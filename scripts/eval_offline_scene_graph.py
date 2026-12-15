#!/usr/bin/env python3
"""路线 A（离线场景图与多模态检索）自动化量化评测入口脚本。

使用示例：
    python3 scripts/eval_offline_scene_graph.py --synthetic
    python3 scripts/eval_offline_scene_graph.py --scene-graph-dir outputs/track_a/scene0000_00 --dataset scannet --dataset-dir data/scannet/scene0000_00
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Dict

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from semantic_map.datasets import create_dataset_adapter
from semantic_map.eval import (
    compute_3d_instance_metrics,
    compute_bbox3d_iou,
    compute_referring_metrics,
    compute_relation_metrics,
)
from semantic_map.offline.pipeline import OfflineSceneGraphPipeline
from semantic_map.offline.schema import GeometryDecompositionResult, SceneGraph
from semantic_map.offline.stage5_retriever import MultimodalSceneGraphRetriever
from semantic_map.perception.feature_extractor import DeterministicMockFeatureExtractor


def evaluate_scene_graph(
    scene_graph_dir: str,
    dataset_cfg: Dict[str, object],
    feature_extractor=None,
) -> Dict[str, object]:
    """对已构建的场景图执行 3D 实例、空间关系与指代检索联合评测。"""
    sg = SceneGraph.load(scene_graph_dir)
    dataset = create_dataset_adapter(dataset_cfg)
    gt_scene = dataset.load_global_scene()

    fe = feature_extractor or DeterministicMockFeatureExtractor()
    retriever = MultimodalSceneGraphRetriever(sg, fe)

    report: Dict[str, object] = {
        "scene_id": sg.scene_id,
        "num_objects": len(sg.objects),
        "num_rooms": len(sg.rooms),
        "num_edges": len(sg.edges),
    }

    # 1) 若存在全局点云与 GT 实例标签，评测 3D 实例 AP@25 / AP@50 / 粘连率 / 分裂率
    cache_dir = Path(scene_graph_dir) / "cache"
    pred_to_gt_node: Dict[int, int] = {}
    if gt_scene.gt_instance_labels is not None and (cache_dir / "stage2_objects.json").is_file():
        from scipy.spatial import cKDTree

        stage2_raw = json.loads((cache_dir / "stage2_objects.json").read_text(encoding="utf-8"))
        geom = GeometryDecompositionResult.load(str(cache_dir))
        pred_inst_down = np.zeros(geom.points.shape[0], dtype=np.int32)
        for raw_obj in stage2_raw["objects"]:
            oid = int(raw_obj["node_id"])
            pt_idx = np.asarray(raw_obj["point_indices"], dtype=int)
            pred_inst_down[pt_idx] = oid

        # 若 Stage A1 开启了体素下采样，通过最近邻 KDTree 将预测实例标签映射回原始 GT 顶点
        if geom.points.shape[0] == gt_scene.global_points.shape[0]:
            pred_inst_gt = pred_inst_down
        else:
            tree = cKDTree(geom.points)
            _, nn_idx = tree.query(gt_scene.global_points, k=1)
            pred_inst_gt = pred_inst_down[nn_idx]

        for raw_obj in stage2_raw["objects"]:
            oid = int(raw_obj["node_id"])
            gt_hits = gt_scene.gt_instance_labels[pred_inst_gt == oid]
            gt_nz = gt_hits[gt_hits > 0]
            if gt_nz.size > 0:
                vals, cnts = np.unique(gt_nz, return_counts=True)
                pred_to_gt_node[oid] = int(vals[np.argmax(cnts)])

        report["instance_3d"] = compute_3d_instance_metrics(
            pred_inst_gt, gt_scene.gt_instance_labels
        )

    # 2) 若存在空间关系真值（如 3DSSG 或合成场景），评测关系边 Precision/Recall/F1
    if gt_scene.gt_relations and pred_to_gt_node:
        report["relations"] = compute_relation_metrics(
            sg.edges, gt_scene.gt_relations, pred_to_gt_node
        )

    # 3) 若存在空间指代查询集（如 ScanRefer / Nr3D / 合成集），评测 Acc@25/50 与 Recall@K
    queries = dataset.load_refer_queries()
    if queries:
        report["referring_retrieval"] = compute_referring_metrics(retriever, queries)

    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="路线 A 离线 3D 场景图与检索量化评测工具")
    parser.add_argument("--synthetic", action="store_true", help="运行合成场景端到端建图并评测")
    parser.add_argument("--scene-graph-dir", type=str, default=None, help="已构建的场景图输出目录")
    parser.add_argument("--dataset", type=str, default="scannet", help="数据集名称")
    parser.add_argument("--dataset-dir", type=str, default="", help="数据集路径")
    parser.add_argument("--scene-id", type=str, default="scene0000_00", help="场景 ID")
    parser.add_argument(
        "--refer-path",
        type=str,
        default=None,
        help="可选：Nr3D/Sr3D CSV 或 Multi3DRefer/ScanRefer JSON 路径",
    )
    parser.add_argument(
        "--label-map",
        type=str,
        default=None,
        help="可选：scannetv2-labels.combined.tsv 路径",
    )
    parser.add_argument(
        "--feature-backend",
        type=str,
        default="mock",
        choices=["mock", "siglip_dinov2"],
        help="检索评测使用的文本特征后端（需与建图阶段保持一致）",
    )
    args = parser.parse_args()

    if args.synthetic:
        from scripts.run_offline_pipeline import _build_synthetic_default_config

        out_dir = args.scene_graph_dir or "./outputs/track_a/synthetic_eval"
        cfg = _build_synthetic_default_config(out_dir)
        OfflineSceneGraphPipeline(cfg).run()
        report = evaluate_scene_graph(out_dir, cfg["dataset"])
    else:
        if not args.scene_graph_dir:
            raise ValueError("非 --synthetic 模式必须提供 --scene-graph-dir")
        from semantic_map.perception.feature_extractor import create_feature_extractor

        fe = create_feature_extractor({"feature_backend": args.feature_backend})
        report = evaluate_scene_graph(
            args.scene_graph_dir,
            {
                "name": args.dataset,
                "root_dir": args.dataset_dir,
                "scene_id": args.scene_id,
                "refer_annotations_path": args.refer_path,
                "label_map_path": args.label_map,
            },
            feature_extractor=fe,
        )

    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
