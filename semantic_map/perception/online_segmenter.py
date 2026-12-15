"""路线 B 在线 2D 实例级开放词汇分割前端与掩码缓存模块（Stage B1）。

相较 v1 的 `grounded_sam.py`，本模块专为在线抗粘连建图设计：
1. **输出独立 2D 实例掩码列表（`List[InstanceMask2D]`）**：绝不将同类别不同物体合并到
   一张单通道灰度语义图中，为后端 `cannot_link` 共视排斥提供决定性的 2D 分离信号；
2. **根治 GroundingDINO 标签粘连**：提供 `assign_labels_by_phrase_spans`，按句点分隔的
   Token 区间独立统计每个预设类别的得分并取 `argmax`，配合 `class_agnostic_nms` 彻底消除
   `'cabinet desk'` 类非法复合标签与重复框；
3. **免自定义 C++ CUDA 编译**：GPU 后端支持 HuggingFace `transformers` 原生 GroundingDINO、
   `ultralytics` YOLO-World / YOLOE 与 PyTorch 原生 SAM 2，无缝兼容 Google Colab 与 RTX 5090；
4. **秒级消融缓存**：内置 `CachedMaskSegmenter` 将单帧 2D 分割结果持久化为 `.npz`，
   方便在无 GPU 或重复调优 3D 防粘连超参数时秒级回放。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_map.datasets.base import FramePacket
from semantic_map.online.config import OnlinePerceptionConfig, OnlineSemanticsConfig


@dataclass
class InstanceMask2D:
    """单个 2D 前景目标实例的独立分割结果。"""

    mask: np.ndarray  # (H, W) bool 独立二值掩码
    class_id: int
    class_name: str
    confidence: float
    bbox_xyxy: Tuple[float, float, float, float]
    is_border_truncated: bool = False  # 掩码是否触碰图像边界（截断视角降权标志）
    feature: Optional[np.ndarray] = None  # L2 归一化视觉外观特征向量
    track_id: Optional[int] = None  # 可选 2D 跨帧跟踪 ID（SAM 2 Memory / Tracker）


def compute_border_truncation(mask: np.ndarray, margin_px: int = 8) -> bool:
    """判断 2D 实例掩码是否紧贴图像四条边界（被视野截断的观测在贝叶斯融合时应降权）。"""
    if not np.any(mask):
        return True
    h, w = mask.shape[:2]
    m = max(1, min(int(margin_px), h // 4, w // 4))
    return bool(
        np.any(mask[:m, :])
        or np.any(mask[h - m :, :])
        or np.any(mask[:, :m])
        or np.any(mask[:, w - m :])
    )


def extract_lightweight_appearance_feature(
    rgb: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """提取零 GPU 依赖的轻量化 HSV 颜色直方图 + RGB 均值视觉特征（32 维 L2 归一化）。

    说明：在无 GPU 本地开发或快速 CPU 回归测试中，该特征可有效区分不同颜色/纹理的
    相邻同类实例；在 GPU 环境下可替换为 MobileCLIP / SigLIP / DINOv2 视觉嵌入。
    """
    if not np.any(mask):
        return np.zeros(32, dtype=np.float32)

    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask_u8 = mask.astype(np.uint8) * 255

    # H(16 bins) + S(8 bins) + V(5 bins) + RGB 归一化均值(3 维) = 32 维
    h_hist = cv2.calcHist([hsv], [0], mask_u8, [16], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], mask_u8, [8], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], mask_u8, [5], [0, 256]).ravel()

    pix_rgb = rgb[mask].astype(np.float32) / 255.0
    rgb_mean = pix_rgb.mean(axis=0)

    feat = np.concatenate(
        [
            h_hist / (h_hist.sum() + 1e-6),
            s_hist / (s_hist.sum() + 1e-6),
            v_hist / (v_hist.sum() + 1e-6),
            rgb_mean,
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(feat))
    return feat / norm if norm > 1e-8 else feat


def assign_labels_by_phrase_spans(
    logits_per_box: np.ndarray,
    token_spans: Sequence[Tuple[int, int]],
    class_names: Sequence[str],
    text_threshold: float = 0.25,
) -> List[Tuple[Optional[str], float]]:
    """按预设类别的精确 Token 区间独立打分取 `argmax`，彻底根治 GroundingDINO 标签粘连。

    传统 `get_phrases_from_posmap(logit > text_threshold)` 会把所有超阈值 Token 拼成字符串，
    导致输出 `'cabinet desk'` 之类的非法组合；本函数对每个预设类别在其专属 Token 区间
    `[start, end)` 上取最大（或均值）激活值并竞争胜出，保证输出 100% 为合法单类别名。

    Args:
        logits_per_box: (K, L) 每个检测框在各文本 Token 上的 Sigmoid 概率。
        token_spans: 长度为 C 的列表，每项为对应类别在 tokenized 序列中的 `[start, end)` 区间。
        class_names: 长度为 C 的合法类别名称列表。
        text_threshold: 最低类别激活阈值，低于该值返回 `(None, max_score)`。

    Returns:
        长度为 K 的 `(matched_class_name_or_None, best_score)` 列表。
    """
    results: List[Tuple[Optional[str], float]] = []
    if logits_per_box.size == 0 or not token_spans:
        return results

    for row in logits_per_box:
        best_cls: Optional[str] = None
        best_score = -1.0
        for (start, end), cls_name in zip(token_spans, class_names):
            if start >= end or start < 0 or end > row.shape[0]:
                continue
            score = float(np.max(row[start:end]))
            if score > best_score:
                best_score = score
                best_cls = cls_name
        if best_cls is not None and best_score >= text_threshold:
            results.append((best_cls, best_score))
        else:
            results.append((None, max(best_score, 0.0)))
    return results


def class_agnostic_nms(
    boxes_xyxy: np.ndarray, scores: np.ndarray, iou_threshold: float = 0.50
) -> List[int]:
    """纯 NumPy 实现的跨类别非极大值抑制（Class-Agnostic NMS），消除同物体重叠多框。"""
    if boxes_xyxy.shape[0] == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = np.argsort(-scores)

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break

        rest = order[1:]
        xx1 = np.maximum(x1[i], x1[rest])
        yy1 = np.maximum(y1[i], y1[rest])
        xx2 = np.minimum(x2[i], x2[rest])
        yy2 = np.minimum(y2[i], y2[rest])

        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        union = areas[i] + areas[rest] - inter
        iou = inter / np.maximum(union, 1e-8)
        order = rest[iou <= iou_threshold]

    return keep


def mask_nms_2d(
    instances: List[InstanceMask2D], iou_threshold: float = 0.65
) -> List[InstanceMask2D]:
    """对 SAM 2 输出的 2D 二值掩码按置信度执行掩码级 NMS，消除嵌套/偏移框生成的重复掩码。"""
    if len(instances) <= 1:
        return instances

    ordered = sorted(instances, key=lambda x: x.confidence, reverse=True)
    kept: List[InstanceMask2D] = []
    for cand in ordered:
        suppressed = False
        for prev in kept:
            inter = int(np.count_nonzero(cand.mask & prev.mask))
            if inter == 0:
                continue
            union = int(np.count_nonzero(cand.mask | prev.mask))
            if (float(inter) / float(max(union, 1))) > iou_threshold:
                suppressed = True
                break
        if not suppressed:
            kept.append(cand)
    return kept


class BaseOnlineSegmenter(ABC):
    """在线 2D 实例分割前端抽象基类。"""

    @abstractmethod
    def segment(self, frame: FramePacket) -> List[InstanceMask2D]:
        """输入单帧数据包，返回当前帧所有前景目标的独立 2D 实例掩码列表。"""


class SyntheticDebugSegmenter(BaseOnlineSegmenter):
    """基于合成场景真值掩码的调试分割器（支持模拟真实分割边界溢出与偶发标签噪声）。

    用途：
    1. 在无 GPU 的本地开发机上端到端验证路线 B 3D 建图与防粘连后端；
    2. 通过 `simulate_mask_dilation_px > 0` 主动注入前景掩码溢出到后方墙壁的噪声，
       验证 `FrameCleaner` 的掩码腐蚀与 MAD 深度主峰过滤是否真正有效！
    """

    def __init__(
        self,
        semantics_cfg: OnlineSemanticsConfig,
        border_margin_px: int = 8,
        simulate_mask_dilation_px: int = 0,
    ) -> None:
        self.semantics_cfg = semantics_cfg
        self.bg_labels = set(semantics_cfg.background_labels)
        self.val2name = semantics_cfg.value_to_name
        self.border_margin_px = int(border_margin_px)
        self.simulate_mask_dilation_px = int(simulate_mask_dilation_px)

    def segment(self, frame: FramePacket) -> List[InstanceMask2D]:
        if frame.debug_instance_mask is None or frame.debug_semantic_mask is None:
            raise ValueError(
                "SyntheticDebugSegmenter 需要 FramePacket 提供 debug_instance_mask 与 debug_semantic_mask"
            )

        inst_map = frame.debug_instance_mask
        sem_map = frame.debug_semantic_mask
        masks_out: List[InstanceMask2D] = []

        for raw_inst_id in np.unique(inst_map):
            if int(raw_inst_id) <= 0:
                continue
            raw_mask = inst_map == raw_inst_id
            if int(raw_mask.sum()) < 16:
                continue

            # 取该 2D 实例内部占比最高的语义类别
            sem_vals, sem_cnts = np.unique(sem_map[raw_mask], return_counts=True)
            class_id = int(sem_vals[np.argmax(sem_cnts)])
            if class_id in self.bg_labels:
                continue

            mask_bool = raw_mask.copy()
            if self.simulate_mask_dilation_px > 0:
                k = 2 * self.simulate_mask_dilation_px + 1
                kernel = np.ones((k, k), np.uint8)
                mask_bool = (
                    cv2.dilate(mask_bool.astype(np.uint8), kernel, iterations=1) > 0
                )

            ys, xs = np.where(mask_bool)
            bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            feat = extract_lightweight_appearance_feature(frame.rgb, mask_bool)

            masks_out.append(
                InstanceMask2D(
                    mask=mask_bool,
                    class_id=class_id,
                    class_name=self.val2name.get(class_id, f"class_{class_id}"),
                    confidence=0.92,
                    bbox_xyxy=bbox,
                    is_border_truncated=compute_border_truncation(
                        mask_bool, margin_px=self.border_margin_px
                    ),
                    feature=feat,
                    track_id=int(raw_inst_id),
                )
            )

        return masks_out


class CachedMaskSegmenter(BaseOnlineSegmenter):
    """2D 实例掩码 `.npz` 磁盘缓存装饰器（Colab / 4090 / 5090 消融实验提速神器）。

    若缓存目录中已存在 `frame_<id>_<side>.npz`，则直接毫秒级读取返回；
    否则调用内部 `inner_segmenter` 推理并将结果压缩落盘供后续复用。
    """

    def __init__(
        self,
        cache_dir: str,
        inner_segmenter: Optional[BaseOnlineSegmenter] = None,
    ) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.inner = inner_segmenter

    def _cache_path(self, frame: FramePacket) -> Path:
        return self.cache_dir / f"frame_{frame.frame_id}_{frame.side}.npz"

    @staticmethod
    def _save(path: Path, instances: List[InstanceMask2D], h: int, w: int) -> None:
        if not instances:
            np.savez_compressed(
                str(path),
                masks=np.zeros((0, h, w), dtype=bool),
                class_ids=np.zeros((0,), dtype=np.int32),
                class_names=np.array([], dtype=str),
                confidences=np.zeros((0,), dtype=np.float32),
                bboxes=np.zeros((0, 4), dtype=np.float32),
                truncated=np.zeros((0,), dtype=bool),
                features=np.zeros((0, 1), dtype=np.float32),
            )
            return

        feat_dim = instances[0].feature.shape[0] if instances[0].feature is not None else 1
        feats = np.stack(
            [
                inst.feature if inst.feature is not None else np.zeros(feat_dim, dtype=np.float32)
                for inst in instances
            ],
            axis=0,
        )
        np.savez_compressed(
            str(path),
            masks=np.stack([inst.mask for inst in instances], axis=0).astype(bool),
            class_ids=np.array([inst.class_id for inst in instances], dtype=np.int32),
            class_names=np.array([inst.class_name for inst in instances], dtype=str),
            confidences=np.array([inst.confidence for inst in instances], dtype=np.float32),
            bboxes=np.array([inst.bbox_xyxy for inst in instances], dtype=np.float32),
            truncated=np.array([inst.is_border_truncated for inst in instances], dtype=bool),
            features=feats.astype(np.float32),
        )

    @staticmethod
    def _load(path: Path) -> List[InstanceMask2D]:
        data = np.load(str(path), allow_pickle=False)
        masks = data["masks"]
        class_ids = data["class_ids"]
        class_names = data["class_names"]
        confidences = data["confidences"]
        bboxes = data["bboxes"]
        truncated = data["truncated"]
        features = data["features"]

        out: List[InstanceMask2D] = []
        for i in range(masks.shape[0]):
            out.append(
                InstanceMask2D(
                    mask=masks[i].astype(bool),
                    class_id=int(class_ids[i]),
                    class_name=str(class_names[i]),
                    confidence=float(confidences[i]),
                    bbox_xyxy=tuple(float(v) for v in bboxes[i]),
                    is_border_truncated=bool(truncated[i]),
                    feature=features[i].astype(np.float32),
                )
            )
        return out

    def segment(self, frame: FramePacket) -> List[InstanceMask2D]:
        cpath = self._cache_path(frame)
        if cpath.is_file():
            return self._load(cpath)
        if self.inner is None:
            raise FileNotFoundError(
                f"未找到掩码缓存文件且未配置内部分割后端: {cpath}"
            )
        instances = self.inner.segment(frame)
        h, w = frame.rgb.shape[:2]
        self._save(cpath, instances, h, w)
        return instances


class HFGroundingSAMSegmenter(BaseOnlineSegmenter):
    """纯 PyTorch 免自定义 C++ CUDA 编译的 HuggingFace GroundingDINO + SAM 2 后端。

    专为 Google Colab 与 RTX 5090 (Blackwell sm_120) 设计，避免原版 GroundingDINO 的
    `ms_deform_attn` 编译失败；内置 Token 区间独立归类与跨类 NMS，彻底消除标签粘连。
    """

    def __init__(
        self,
        perception_cfg: OnlinePerceptionConfig,
        semantics_cfg: OnlineSemanticsConfig,
        border_margin_px: int = 8,
    ) -> None:
        self.cfg = perception_cfg
        self.semantics_cfg = semantics_cfg
        self.border_margin_px = int(border_margin_px)
        self.fg_classes = semantics_cfg.foreground_classes
        self.name2val = semantics_cfg.name_to_value

        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self._torch = torch
        self.device = (
            torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
            if perception_cfg.device == "auto"
            else torch.device(perception_cfg.device)
        )
        self.dino_processor = AutoProcessor.from_pretrained(perception_cfg.dino_model_id)
        self.dino_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            perception_cfg.dino_model_id
        ).to(self.device)
        self.dino_model.eval()

        # 优先尝试加载 SAM 2，若环境仅安装了 transformers SamModel 则回退到标准 SAM
        self._sam2_predictor = None
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self._sam2_predictor = SAM2ImagePredictor.from_pretrained(
                perception_cfg.sam_model_id, device=str(self.device)
            )
        except ImportError:
            self.sam_processor = SamProcessor.from_pretrained("facebook/sam-vit-base")
            self.sam_model = SamModel.from_pretrained("facebook/sam-vit-base").to(self.device)
            self.sam_model.eval()

        # 预计算每个预设类别在 tokenized caption 中的精确区间（消除标签粘连）
        self.caption = " . ".join(self.fg_classes) + " ."
        self.token_spans = self._compute_phrase_token_spans()

    def _compute_phrase_token_spans(self) -> List[Tuple[int, int]]:
        tokenizer = self.dino_processor.tokenizer
        input_ids = tokenizer(self.caption)["input_ids"]
        dot_id = tokenizer.convert_tokens_to_ids(".")
        spans: List[Tuple[int, int]] = []
        # 跳过首尾特殊 token ([CLS], [SEP])，按 '.' 切分出每个短语对应的 Token 下标区间
        cur_start = 1
        for idx in range(1, len(input_ids) - 1):
            if input_ids[idx] == dot_id:
                if idx > cur_start:
                    spans.append((cur_start, idx))
                cur_start = idx + 1
        if cur_start < len(input_ids) - 1:
            spans.append((cur_start, len(input_ids) - 1))
        return spans[: len(self.fg_classes)]

    def segment(self, frame: FramePacket) -> List[InstanceMask2D]:
        from PIL import Image

        torch = self._torch
        pil_img = Image.fromarray(frame.rgb)
        h, w = frame.rgb.shape[:2]

        inputs = self.dino_processor(images=pil_img, text=self.caption, return_tensors="pt").to(
            self.device
        )
        use_amp = self.cfg.use_fp16 and self.device.type == "cuda"
        with torch.no_grad(), torch.amp.autocast(device_type=self.device.type, enabled=use_amp):
            outputs = self.dino_model(**inputs)

        logits = outputs.logits[0].sigmoid().float().cpu().numpy()  # (nq, L)
        boxes_cxcywh = outputs.pred_boxes[0].float().cpu().numpy()  # (nq, 4)

        max_scores = logits.max(axis=1)
        keep_box = max_scores >= self.cfg.box_threshold
        if not np.any(keep_box):
            return []

        logits_f = logits[keep_box]
        boxes_f = boxes_cxcywh[keep_box]

        # 1) Token 区间独立归类（彻底杜绝 'cabinet desk' 粘连）
        assigned = assign_labels_by_phrase_spans(
            logits_f, self.token_spans, self.fg_classes, self.cfg.text_threshold
        )
        valid_idxs = [i for i, (cname, _) in enumerate(assigned) if cname is not None]
        if not valid_idxs:
            return []

        boxes_sel = boxes_f[valid_idxs]
        # 归一化 (cx, cy, w, h) -> 像素坐标 (x1, y1, x2, y2)
        cx, cy, bw, bh = boxes_sel[:, 0] * w, boxes_sel[:, 1] * h, boxes_sel[:, 2] * w, boxes_sel[:, 3] * h
        xyxy = np.stack([cx - bw * 0.5, cy - bh * 0.5, cx + bw * 0.5, cy + bh * 0.5], axis=-1)
        xyxy[:, [0, 2]] = np.clip(xyxy[:, [0, 2]], 0, w - 1)
        xyxy[:, [1, 3]] = np.clip(xyxy[:, [1, 3]], 0, h - 1)

        names_sel = [assigned[i][0] for i in valid_idxs]
        scores_sel = np.array([assigned[i][1] for i in valid_idxs], dtype=np.float32)

        # 2) 跨类别 NMS 去重
        nms_keep = class_agnostic_nms(xyxy, scores_sel, iou_threshold=self.cfg.nms_iou_threshold)
        xyxy = xyxy[nms_keep]
        names_sel = [names_sel[i] for i in nms_keep]
        scores_sel = scores_sel[nms_keep]

        # 3) SAM 2 / SAM 框提示生成独立二值掩码
        if self._sam2_predictor is not None:
            self._sam2_predictor.set_image(frame.rgb)
            raw_masks, _, _ = self._sam2_predictor.predict(box=xyxy, multimask_output=False)
            if raw_masks.ndim == 4:
                raw_masks = raw_masks[:, 0]
            elif raw_masks.ndim == 2:
                raw_masks = raw_masks[None, ...]
            bin_masks = raw_masks.astype(bool)
        else:
            sam_in = self.sam_processor(
                pil_img, input_boxes=[xyxy.tolist()], return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                sam_out = self.sam_model(**sam_in)
            post_masks = self.sam_processor.image_processor.post_process_masks(
                sam_out.pred_masks.cpu(),
                sam_in["original_sizes"].cpu(),
                sam_in["reshaped_input_sizes"].cpu(),
            )[0]
            bin_masks = post_masks[:, 0].numpy().astype(bool)

        instances: List[InstanceMask2D] = []
        for idx in range(len(names_sel)):
            m = bin_masks[idx]
            if int(m.sum()) < 16:
                continue
            cname = str(names_sel[idx])
            instances.append(
                InstanceMask2D(
                    mask=m,
                    class_id=int(self.name2val[cname]),
                    class_name=cname,
                    confidence=float(scores_sel[idx]),
                    bbox_xyxy=tuple(float(v) for v in xyxy[idx]),
                    is_border_truncated=compute_border_truncation(m, self.border_margin_px),
                    feature=extract_lightweight_appearance_feature(frame.rgb, m),
                )
            )
        return mask_nms_2d(instances, iou_threshold=self.cfg.mask_nms_iou_threshold)


class YOLOWorldSAMSegmenter(BaseOnlineSegmenter):
    """实时机载后端：Ultralytics YOLO-World v2 / YOLOE + 可选 SAM 2 框转掩码。

    天然具备“文本特征离线重参数化 + 独立 class_id 输出”优势，彻底无标签粘连且帧率高。
    """

    def __init__(
        self,
        perception_cfg: OnlinePerceptionConfig,
        semantics_cfg: OnlineSemanticsConfig,
        border_margin_px: int = 8,
    ) -> None:
        from ultralytics import YOLOWorld

        self.cfg = perception_cfg
        self.border_margin_px = int(border_margin_px)
        self.fg_classes = semantics_cfg.foreground_classes
        self.name2val = semantics_cfg.name_to_value

        self.detector = YOLOWorld(perception_cfg.yolo_world_weights)
        self.detector.set_classes(self.fg_classes)

        self._sam2_predictor = None
        try:
            import torch
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            if perception_cfg.device == "auto":
                dev = "cuda:0" if torch.cuda.is_available() else "cpu"
            else:
                dev = perception_cfg.device
            self._sam2_predictor = SAM2ImagePredictor.from_pretrained(
                perception_cfg.sam_model_id, device=dev
            )
        except ImportError:
            self._sam2_predictor = None

    def segment(self, frame: FramePacket) -> List[InstanceMask2D]:
        h, w = frame.rgb.shape[:2]
        bgr = np.ascontiguousarray(frame.rgb[:, :, ::-1])
        res = self.detector.predict(
            bgr,  # ultralytics 默认 BGR 连续内存 NumPy
            conf=self.cfg.box_threshold,
            iou=self.cfg.nms_iou_threshold,
            verbose=False,
        )[0]
        if res.boxes is None or len(res.boxes) == 0:
            return []

        xyxy = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        cls_idxs = res.boxes.cls.cpu().numpy().astype(int)

        if self._sam2_predictor is not None:
            self._sam2_predictor.set_image(frame.rgb)
            raw_masks, _, _ = self._sam2_predictor.predict(box=xyxy, multimask_output=False)
            if raw_masks.ndim == 4:
                raw_masks = raw_masks[:, 0]
            elif raw_masks.ndim == 2:
                raw_masks = raw_masks[None, ...]
            bin_masks = raw_masks.astype(bool)
        elif getattr(res, "masks", None) is not None:
            bin_masks = res.masks.data.cpu().numpy().astype(bool)
        else:
            # 无独立分割头时回退为收缩 10% 后的框内掩码（配合 FrameCleaner 的 MAD 过滤依然可用）
            bin_masks = np.zeros((xyxy.shape[0], h, w), dtype=bool)
            for i, (x1, y1, x2, y2) in enumerate(xyxy):
                dx, dy = (x2 - x1) * 0.1, (y2 - y1) * 0.1
                bin_masks[
                    i,
                    max(0, int(y1 + dy)) : min(h, int(y2 - dy)),
                    max(0, int(x1 + dx)) : min(w, int(x2 - dx)),
                ] = True

        instances: List[InstanceMask2D] = []
        for i in range(xyxy.shape[0]):
            m = bin_masks[i]
            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0
            if int(m.sum()) < 16:
                continue
            cname = self.fg_classes[int(cls_idxs[i])]
            instances.append(
                InstanceMask2D(
                    mask=m,
                    class_id=int(self.name2val[cname]),
                    class_name=cname,
                    confidence=float(confs[i]),
                    bbox_xyxy=tuple(float(v) for v in xyxy[i]),
                    is_border_truncated=compute_border_truncation(m, self.border_margin_px),
                    feature=extract_lightweight_appearance_feature(frame.rgb, m),
                )
            )
        return mask_nms_2d(instances, iou_threshold=self.cfg.mask_nms_iou_threshold)


def build_online_segmenter(
    perception_cfg: OnlinePerceptionConfig,
    semantics_cfg: OnlineSemanticsConfig,
    border_margin_px: int = 8,
) -> BaseOnlineSegmenter:
    """工厂函数：按配置构建在线 2D 实例分割器，并按需套入 `.npz` 磁盘缓存装饰器。"""
    backend = perception_cfg.backend.strip().lower()
    if backend == "cached":
        if not perception_cfg.mask_cache_dir:
            raise ValueError("backend='cached' 时必须指定 perception.mask_cache_dir")
        return CachedMaskSegmenter(cache_dir=perception_cfg.mask_cache_dir, inner_segmenter=None)

    if backend == "synthetic":
        inner: BaseOnlineSegmenter = SyntheticDebugSegmenter(
            semantics_cfg=semantics_cfg, border_margin_px=border_margin_px
        )
    elif backend == "hf_grounding_sam":
        inner = HFGroundingSAMSegmenter(
            perception_cfg=perception_cfg,
            semantics_cfg=semantics_cfg,
            border_margin_px=border_margin_px,
        )
    elif backend == "yolo_world_sam":
        inner = YOLOWorldSAMSegmenter(
            perception_cfg=perception_cfg,
            semantics_cfg=semantics_cfg,
            border_margin_px=border_margin_px,
        )
    else:
        raise ValueError(
            f"不支持的感知后端 '{backend}'，可选: synthetic / cached / hf_grounding_sam / yolo_world_sam"
        )

    if perception_cfg.mask_cache_dir:
        return CachedMaskSegmenter(
            cache_dir=perception_cfg.mask_cache_dir, inner_segmenter=inner
        )
    return inner
