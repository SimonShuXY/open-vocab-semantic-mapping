"""v2 免编译 2D 开放词汇实例分割统一接口（路线 A 与路线 B 共享）。

设计目标：
1. **输出独立 2D 实例掩码列表（`List[Mask2DInstance]`）**：彻底取代 v1 将同类别不同物体
   合并到一张灰度图的做法，为路线 A 超点亲和度聚类与路线 B 2D 共视排斥奠定基础；
2. **跨平台免 C++ CUDA 编译**：提供 HuggingFace `transformers` 版 GroundingDINO + SAM 2 /
   SAM 后端，天然兼容 Colab、RTX 4090 与 RTX 5090 (Blackwell `sm_120`, CUDA 12.8)；
3. **内置 `MockOpenVocabSegmenter`**：配合合成数据集可在无 GPU 环境下验证全链路逻辑。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from semantic_map.datasets.base import FramePacket


@dataclass
class Mask2DInstance:
    """单帧图像中的单个 2D 实例分割结果。"""

    instance_id: int  # 帧内唯一实例编号（从 1 开始）
    label: str  # 唯一合法语义类别名（绝无拼接粘连短语）
    score: float  # 检测置信度 [0, 1]
    bbox_xyxy: Tuple[float, float, float, float]  # [x0, y0, x1, y1]
    mask: np.ndarray  # (H, W) bool 掩码
    area_px: int  # 有效前景像素面积
    is_border_truncated: bool = False  # 掩码是否触碰图像边界（截断视角降权依据）


def compute_border_truncated(mask: np.ndarray, margin: int = 2) -> bool:
    """判断 2D 二值掩码是否触碰图像四边（用于视角完整性评分）。"""
    if mask.size == 0:
        return True
    return bool(
        np.any(mask[:margin, :])
        or np.any(mask[-margin:, :])
        or np.any(mask[:, :margin])
        or np.any(mask[:, -margin:])
    )


def compute_box_iou_xyxy(box_a: Sequence[float], box_b: Sequence[float]) -> float:
    """计算两个 [x0, y0, x1, y1] 框的交并比（纯 NumPy，无 torch 依赖）。"""
    x0 = max(float(box_a[0]), float(box_b[0]))
    y0 = max(float(box_a[1]), float(box_b[1]))
    x1 = min(float(box_a[2]), float(box_b[2]))
    y1 = min(float(box_a[3]), float(box_b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(box_a[2]) - float(box_a[0])) * max(
        0.0, float(box_a[3]) - float(box_a[1])
    )
    area_b = max(0.0, float(box_b[2]) - float(box_b[0])) * max(
        0.0, float(box_b[3]) - float(box_b[1])
    )
    denom = area_a + area_b - inter
    return inter / denom if denom > 1e-6 else 0.0


def class_agnostic_nms(
    boxes: Sequence[Tuple[float, float, float, float]],
    scores: Sequence[float],
    iou_threshold: float = 0.5,
) -> List[int]:
    """跨类别非极大值抑制，消除同一物体被重复检出多个高度重叠框的问题。"""
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    kept: List[int] = []
    for idx in order:
        if all(
            compute_box_iou_xyxy(boxes[idx], boxes[k]) < iou_threshold for k in kept
        ):
            kept.append(idx)
    return kept


class BaseOpenVocabSegmenter(ABC):
    """2D 开放词汇实例分割器统一抽象基类。"""

    @abstractmethod
    def segment_frame(self, frame: FramePacket) -> List[Mask2DInstance]:
        """对单帧 `FramePacket` 输出独立 2D 实例掩码列表。"""


class MockOpenVocabSegmenter(BaseOpenVocabSegmenter):
    """用于无 GPU 单元测试与端到端流水线验证的确定性分割后端。"""

    def __init__(self, min_mask_area_px: int = 30) -> None:
        self.min_mask_area_px = min_mask_area_px

    def segment_frame(self, frame: FramePacket) -> List[Mask2DInstance]:
        gt_items = frame.metadata.get("synthetic_gt_2d", [])
        instances: List[Mask2DInstance] = []
        inst_counter = 1
        for item in gt_items:
            mask = np.asarray(item["mask"], dtype=bool)
            area = int(mask.sum())
            if area < self.min_mask_area_px:
                continue
            ys, xs = np.where(mask)
            bbox = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            instances.append(
                Mask2DInstance(
                    instance_id=inst_counter,
                    label=str(item["label"]),
                    score=0.92,
                    bbox_xyxy=bbox,
                    mask=mask,
                    area_px=area,
                    is_border_truncated=compute_border_truncated(mask),
                )
            )
            inst_counter += 1
        return instances


class HFGroundedSAM2Segmenter(BaseOpenVocabSegmenter):
    """基于 HuggingFace `transformers` 的纯 PyTorch 免编译 GroundingDINO + SAM2/SAM 分割器。

    特点：
    - 无需编译 `ms_deform_attn` C++ CUDA 扩展，原生适配 Colab、RTX 4090 与 RTX 5090；
    - 内置跨类别 NMS 与最小面积过滤，输出严格独立的 `Mask2DInstance` 列表。
    """

    def __init__(
        self,
        prompt_classes: Sequence[str],
        detector_model: str = "IDEA-Research/grounding-dino-base",
        segmenter_model: str = "facebook/sam2.1-hiera-base-plus",
        box_threshold: float = 0.35,
        text_threshold: float = 0.30,
        nms_iou_threshold: float = 0.50,
        min_mask_area_px: int = 200,
        use_fp16: bool = True,
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import (
            AutoModelForZeroShotObjectDetection,
            AutoProcessor,
            SamModel,
            SamProcessor,
        )

        self._torch = torch
        self.prompt_classes = [c.strip().lower() for c in prompt_classes if c.strip()]
        self.text_prompt = ". ".join(self.prompt_classes) + "."
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.nms_iou_threshold = nms_iou_threshold
        self.min_mask_area_px = min_mask_area_px
        self.use_fp16 = use_fp16

        if device == "auto":
            self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        self.det_processor = AutoProcessor.from_pretrained(detector_model)
        self.det_model = AutoModelForZeroShotObjectDetection.from_pretrained(
            detector_model
        ).to(self.device)
        self.det_model.eval()

        # 优先尝试 SAM 2 (sam2 包)，若未安装则平滑回退至 transformers SamModel
        self._use_sam2_pkg = False
        try:
            from sam2.sam2_image_predictor import SAM2ImagePredictor

            self.sam2_predictor = SAM2ImagePredictor.from_pretrained(
                segmenter_model, device=self.device
            )
            self._use_sam2_pkg = True
        except ImportError:
            fallback_sam = "facebook/sam-vit-base"
            self.sam_processor = SamProcessor.from_pretrained(fallback_sam)
            self.sam_model = SamModel.from_pretrained(fallback_sam).to(self.device)
            self.sam_model.eval()

    def _canonicalize_label(self, raw_label: str) -> Optional[str]:
        """将检测器返回短语规整到最匹配的单一预设类别，杜绝拼接脏标签。"""
        text = raw_label.strip().lower()
        if text in self.prompt_classes:
            return text
        for cls in self.prompt_classes:
            if cls in text or text in cls:
                return cls
        return text if text else None

    def segment_frame(self, frame: FramePacket) -> List[Mask2DInstance]:
        import inspect
        from PIL import Image

        torch = self._torch
        rgb = frame.rgb
        h, w = rgb.shape[:2]
        pil_img = Image.fromarray(rgb)

        inputs = self.det_processor(
            images=pil_img, text=self.text_prompt, return_tensors="pt"
        ).to(self.device)

        # T4 上 GroundingDINO 使用 FP16 偶发 NaN，支持 BF16 时优先用 BF16，否则安全使用 FP32
        use_bf16 = (
            self.use_fp16
            and self.device.startswith("cuda")
            and torch.cuda.is_bf16_supported()
        )
        with torch.no_grad(), torch.amp.autocast(
            "cuda", dtype=torch.bfloat16, enabled=use_bf16
        ):
            outputs = self.det_model(**inputs)

        # 兼容 transformers 旧版 (box_threshold) 与 4.49+ 新版 (threshold) 参数签名
        pp_fn = self.det_processor.post_process_grounded_object_detection
        pp_params = inspect.signature(pp_fn).parameters
        pp_kwargs = {
            "text_threshold": self.text_threshold,
            "target_sizes": [(h, w)],
        }
        if "threshold" in pp_params and "box_threshold" not in pp_params:
            pp_kwargs["threshold"] = self.box_threshold
        else:
            pp_kwargs["box_threshold"] = self.box_threshold

        det = pp_fn(outputs, inputs.input_ids, **pp_kwargs)[0]

        raw_boxes = det["boxes"].cpu().numpy().tolist()
        raw_scores = det["scores"].cpu().numpy().tolist()
        raw_labels = det.get("text_labels") or det.get("labels", [])
        if not raw_boxes:
            return []

        kept_idxs = class_agnostic_nms(
            raw_boxes, raw_scores, iou_threshold=self.nms_iou_threshold
        )
        boxes_kept = [tuple(float(v) for v in raw_boxes[i]) for i in kept_idxs]
        scores_kept = [float(raw_scores[i]) for i in kept_idxs]
        labels_kept = [self._canonicalize_label(str(raw_labels[i])) for i in kept_idxs]

        # 执行 SAM 2 或 transformers SAM 掩码预测
        masks_list: List[np.ndarray] = []
        if self._use_sam2_pkg:
            self.sam2_predictor.set_image(rgb)
            box_arr = np.array(boxes_kept, dtype=np.float32)
            with torch.no_grad(), torch.amp.autocast(
                "cuda", dtype=torch.bfloat16, enabled=use_bf16
            ):
                masks_pred, _, _ = self.sam2_predictor.predict(
                    box=box_arr, multimask_output=False
                )
            if masks_pred.ndim == 3:
                masks_pred = masks_pred[None, ...]
            masks_list = [np.squeeze(m).astype(bool) for m in masks_pred]
        else:
            # SamProcessor 要求内层坐标为纯 list 而非 tuple
            input_boxes_list = [[list(b) for b in boxes_kept]]
            sam_inputs = self.sam_processor(
                pil_img, input_boxes=input_boxes_list, return_tensors="pt"
            ).to(self.device)
            with torch.no_grad():
                sam_out = self.sam_model(**sam_inputs, multimask_output=False)
            post_masks = self.sam_processor.image_processor.post_process_masks(
                sam_out.pred_masks.cpu(),
                sam_inputs["original_sizes"].cpu(),
                sam_inputs["reshaped_input_sizes"].cpu(),
            )[0]
            masks_list = [(np.squeeze(m.numpy()) > 0) for m in post_masks]

        instances: List[Mask2DInstance] = []
        inst_id = 1
        for box, score, label, mask in zip(
            boxes_kept, scores_kept, labels_kept, masks_list
        ):
            if label is None:
                continue
            area = int(mask.sum())
            if area < self.min_mask_area_px:
                continue
            instances.append(
                Mask2DInstance(
                    instance_id=inst_id,
                    label=label,
                    score=score,
                    bbox_xyxy=box,
                    mask=mask,
                    area_px=area,
                    is_border_truncated=compute_border_truncated(mask),
                )
            )
            inst_id += 1
        return instances


def create_open_vocab_segmenter(perception_cfg: Dict[str, object]) -> BaseOpenVocabSegmenter:
    """根据配置工厂化构建 2D 开放词汇实例分割器。"""
    backend = str(perception_cfg.get("backend", "mock")).lower()
    if backend == "mock":
        return MockOpenVocabSegmenter(
            min_mask_area_px=int(perception_cfg.get("min_mask_area_px", 30))
        )
    if backend == "hf_grounded_sam2":
        return HFGroundedSAM2Segmenter(
            prompt_classes=perception_cfg.get("prompt_classes", []),
            detector_model=str(
                perception_cfg.get("detector_model", "IDEA-Research/grounding-dino-base")
            ),
            segmenter_model=str(
                perception_cfg.get("segmenter_model", "facebook/sam2.1-hiera-base-plus")
            ),
            box_threshold=float(perception_cfg.get("box_threshold", 0.35)),
            text_threshold=float(perception_cfg.get("text_threshold", 0.30)),
            nms_iou_threshold=float(perception_cfg.get("nms_iou_threshold", 0.50)),
            min_mask_area_px=int(perception_cfg.get("min_mask_area_px", 200)),
            use_fp16=bool(perception_cfg.get("use_fp16", True)),
            device=str(perception_cfg.get("device", "auto")),
        )
    raise ValueError(f"暂不支持的感知后端 '{backend}'，可选: mock, hf_grounded_sam2")
