"""路线 A Stage A3：Top-K 多样性视角优选、多模态特征聚合与 VLM 物体属性富化。

上游输入：
- Stage A2 产出的初始 `List[ObjectNode]` 与 `candidate_views_by_node_id`
- 关键帧图像索引 `frame_id -> FramePacket`
- 多模态特征提取器 `BaseFeatureExtractor`（CLIP/SigLIP + DINOv2）与可选 `VLMClient`

下游输出：
- 富化后的 `List[ObjectNode]`（每个节点具备 Top-K 裁剪/上下文图路径、L2 归一化多模态视觉/文本
  向量、结构化颜色/材质/状态/功能用途/自然语言描述卡片）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

from semantic_map.datasets.base import FramePacket
from semantic_map.offline.schema import ObjectNode, ViewObservation
from semantic_map.perception.feature_extractor import BaseFeatureExtractor, l2_normalize


# 常见室内物体默认功能用途先验（在关闭 VLM 的离线快速模式下作为启发式回退）
DEFAULT_AFFORDANCE_HINTS: Dict[str, str] = {
    "chair": "sitting and resting near a desk or table",
    "desk": "working, placing monitors, laptops, and books",
    "table": "placing items, dining, or holding meetings",
    "monitor": "displaying computer screen output",
    "television": "displaying video and media content",
    "red fire box": "emergency fire safety and firefighting equipment",
    "fire extinguisher": "emergency fire suppression",
    "black cabinet": "storing documents, supplies, and equipment",
    "cabinet": "storing items and organizing room supplies",
    "door": "entering or exiting between connected rooms",
    "sofa": "seating multiple people comfortably",
    "bed": "sleeping and resting",
    "refrigerator": "cooling and storing food and drinks",
}


def _describe_dominant_color(crop_rgb: np.ndarray) -> str:
    """从物体紧致裁剪图中心区域估计主色调英文关键词（供无 VLM 模式回退）。"""
    h, w = crop_rgb.shape[:2]
    center = crop_rgb[h // 4 : max(h // 4 + 1, 3 * h // 4), w // 4 : max(w // 4 + 1, 3 * w // 4)]
    r, g, b = [float(v) for v in center.mean(axis=(0, 1))]
    if r > 150 and g < 90 and b < 90:
        return "red"
    if b > 135 and r < 95:
        return "blue"
    if g > 135 and r < 95 and b < 95:
        return "green"
    if (r + g + b) / 3.0 < 68:
        return "black"
    if (r + g + b) / 3.0 > 205:
        return "white"
    if r > 125 and g > 85 and b < 90:
        return "wooden brown"
    return "neutral gray"


def _crop_with_scale(
    rgb: np.ndarray, bbox_xyxy: List[float], scale: float = 1.0
) -> np.ndarray:
    """按给定缩放系数裁剪紧致区域（`scale=1.0`）或带周边环境的上下文图（`scale=1.5`）。"""
    h, w = rgb.shape[:2]
    x0, y0, x1, y1 = bbox_xyxy
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    bw, bh = max(4.0, (x1 - x0) * scale), max(4.0, (y1 - y0) * scale)

    nx0 = max(0, int(round(cx - bw * 0.5)))
    ny0 = max(0, int(round(cy - bh * 0.5)))
    nx1 = min(w, int(round(cx + bw * 0.5)))
    ny1 = min(h, int(round(cy + bh * 0.5)))
    if nx1 <= nx0 or ny1 <= ny0:
        return rgb
    return rgb[ny0:ny1, nx0:nx1].copy()


class ObjectNodeEnricher:
    """Stage A3 执行器：多样性视角筛选 + 多模态特征融合 + VLM 语义属性卡片生成。"""

    def __init__(
        self,
        cfg: Dict[str, object],
        feature_extractor: BaseFeatureExtractor,
        vlm_client=None,
    ) -> None:
        self.cfg = cfg
        self.feature_extractor = feature_extractor
        self.vlm_client = vlm_client

    def select_diverse_top_k_views(
        self, candidates: List[ViewObservation]
    ) -> List[ViewObservation]:
        """综合覆盖率、中心度、非截断完整性与视角夹角多样性贪心选出 Top-K 视角。"""
        if not candidates:
            return []

        top_k = int(self.cfg.get("top_k_views", 4))
        w_cov = float(self.cfg.get("weight_coverage", 0.45))
        w_cen = float(self.cfg.get("weight_centerness", 0.25))
        w_nb = float(self.cfg.get("weight_non_border", 0.30))
        min_sep_cos = float(
            np.cos(np.radians(float(self.cfg.get("min_view_angle_sep_deg", 20.0))))
        )

        scored: List[Tuple[float, ViewObservation]] = []
        for obs in candidates:
            non_border = 0.0 if obs.is_border_truncated else 1.0
            # 结合检测置信度调节视角总分
            q = (w_cov * obs.coverage + w_cen * obs.centerness + w_nb * non_border) * (
                0.5 + 0.5 * obs.score
            )
            scored.append((q, obs))
        scored.sort(key=lambda item: item[0], reverse=True)

        selected: List[ViewObservation] = []
        fallback: List[ViewObservation] = []
        for q_score, obs in scored:
            obs_dir = np.asarray(obs.view_direction, dtype=np.float64)
            is_diverse = all(
                float(np.dot(obs_dir, np.asarray(s.view_direction, dtype=np.float64)))
                <= min_sep_cos
                for s in selected
            )
            obs.score = float(q_score)
            if is_diverse:
                selected.append(obs)
                if len(selected) >= top_k:
                    break
            else:
                fallback.append(obs)

        # 若满足大夹角约束的视角不足 top_k，从剩余高分视角补齐
        for obs in fallback:
            if len(selected) >= top_k:
                break
            selected.append(obs)
        return selected

    def _enrich_attributes_with_vlm(
        self, obj: ObjectNode, best_context_rgb: np.ndarray, dominant_color: str
    ) -> None:
        """调用 VLM 生成结构化属性卡片；若未启用 VLM 或解析失败则平滑回退启发式描述。"""
        default_aff = DEFAULT_AFFORDANCE_HINTS.get(
            obj.category.lower(), f"general indoor object ({obj.category})"
        )
        obj.color_desc = dominant_color
        obj.material_desc = "wood" if "wooden" in dominant_color else "composite"
        obj.state_desc = "static"
        obj.affordance = default_aff
        obj.caption = (
            f"A {dominant_color} {obj.category} "
            f"(size {obj.extent[0]:.2f}m x {obj.extent[1]:.2f}m x {obj.extent[2]:.2f}m) "
            f"used for {default_aff}."
        )

        if not bool(self.cfg.get("enable_vlm", False)) or self.vlm_client is None:
            return

        prompt = (
            f"You are analyzing a 3D indoor object highlighted in green, initially detected as '{obj.category}'. "
            "Respond ONLY with a valid JSON object containing keys: "
            "color, material, state, affordance, synonyms (list of strings), detailed_caption."
        )
        try:
            raw = self.vlm_client(prompt, Image.fromarray(best_context_rgb))
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                obj.color_desc = str(parsed.get("color", obj.color_desc))
                obj.material_desc = str(parsed.get("material", obj.material_desc))
                obj.state_desc = str(parsed.get("state", obj.state_desc))
                obj.affordance = str(parsed.get("affordance", obj.affordance))
                if isinstance(parsed.get("synonyms"), list):
                    obj.synonyms = [str(s) for s in parsed["synonyms"]]
                if parsed.get("detailed_caption"):
                    obj.caption = str(parsed["detailed_caption"])
        except Exception as exc:
            print(f"[StageA3] VLM 属性卡片解析失败（对象 {obj.node_id}），使用启发式回退: {exc}")

    def run(
        self,
        objects: List[ObjectNode],
        candidate_views: Dict[int, List[ViewObservation]],
        frame_map: Dict[int, FramePacket],
        views_output_dir: str,
    ) -> List[ObjectNode]:
        """对所有 3D 物体节点执行视角归档、多模态视觉/文本嵌入聚合与属性富化。"""
        views_root = Path(views_output_dir)
        views_root.mkdir(parents=True, exist_ok=True)
        ctx_scale = float(self.cfg.get("context_crop_scale", 1.5))

        for obj in objects:
            selected = self.select_diverse_top_k_views(
                candidate_views.get(obj.node_id, [])
            )
            obj.top_views = selected

            obj_dir = views_root / f"obj_{obj.node_id:03d}_{obj.category.replace(' ', '_')}"
            obj_dir.mkdir(parents=True, exist_ok=True)

            clip_vecs: List[np.ndarray] = []
            dino_vecs: List[np.ndarray] = []
            weights: List[float] = []
            best_ctx_rgb: Optional[np.ndarray] = None
            dominant_color = "neutral"

            for rank, view in enumerate(selected):
                frame = frame_map.get(view.frame_id)
                if frame is None:
                    continue

                tight_rgb = _crop_with_scale(frame.rgb, view.bbox_xyxy, scale=1.0)
                ctx_rgb = _crop_with_scale(frame.rgb, view.bbox_xyxy, scale=ctx_scale)

                # 在全图上绘制绿色高亮框再裁剪上下文图，供 VLM 明确聚焦目标物体
                annotated = frame.rgb.copy()
                x0, y0, x1, y1 = [int(round(v)) for v in view.bbox_xyxy]
                cv2.rectangle(annotated, (x0, y0), (x1, y1), (0, 255, 0), 2)
                ctx_hl = _crop_with_scale(annotated, view.bbox_xyxy, scale=ctx_scale)

                crop_path = obj_dir / f"top{rank}_f{view.frame_id}_tight.jpg"
                ctx_path = obj_dir / f"top{rank}_f{view.frame_id}_ctx.jpg"
                cv2.imwrite(str(crop_path), cv2.cvtColor(tight_rgb, cv2.COLOR_RGB2BGR))
                cv2.imwrite(str(ctx_path), cv2.cvtColor(ctx_hl, cv2.COLOR_RGB2BGR))
                view.crop_path = str(crop_path)
                view.context_path = str(ctx_path)

                if rank == 0:
                    best_ctx_rgb = ctx_hl
                    dominant_color = _describe_dominant_color(tight_rgb)

                w = max(1e-3, float(view.score))
                clip_tight = self.feature_extractor.encode_image_clip(tight_rgb)
                clip_ctx = self.feature_extractor.encode_image_clip(ctx_rgb)
                # 紧致图权重 0.7 + 上下文图权重 0.3，兼顾物体自身外观与周边语境
                clip_vecs.append(l2_normalize(0.7 * clip_tight + 0.3 * clip_ctx))
                dino_vecs.append(self.feature_extractor.encode_image_dino(tight_rgb))
                weights.append(w)

            # 生成结构化属性卡片并提取文本语义嵌入
            if best_ctx_rgb is not None:
                self._enrich_attributes_with_vlm(obj, best_ctx_rgb, dominant_color)
            else:
                obj.caption = f"An indoor {obj.category}."

            if clip_vecs:
                w_arr = np.asarray(weights, dtype=np.float32)[:, None]
                obj.clip_visual_emb = l2_normalize(
                    (np.stack(clip_vecs, axis=0) * w_arr).sum(axis=0)
                )
                obj.dino_visual_emb = l2_normalize(
                    (np.stack(dino_vecs, axis=0) * w_arr).sum(axis=0)
                )
            else:
                obj.clip_visual_emb = self.feature_extractor.encode_text_clip(obj.category)
                obj.dino_visual_emb = np.zeros(
                    self.feature_extractor.dino_dim, dtype=np.float32
                )

            rich_text = (
                f"{obj.category}. {obj.color_desc} {obj.material_desc}. "
                f"{obj.affordance}. {obj.caption} {' '.join(obj.synonyms)}"
            )
            obj.clip_text_emb = self.feature_extractor.encode_text_clip(rich_text)

        return objects
