"""基于 GroundingDINO + SAM 的 2D 开放词汇语义分割封装模块。

该模块整理自原始 `GroundedSegmentAnything/grounded_sam_demo.py`，保留核心检测与
分割算法流程，重点完成以下规范化改造与缺陷修复：
1. 消除与 275MB 第三方仓库目录的强耦合，支持通过 pip 安装或指定 `third_party_root` 导入。
2. 消除同一张图片重复从磁盘读取（PIL + cv2.imread）的冗余操作，并保证 GroundingDINO
   与 SAM 均使用经过 EXIF 方向校正后的一致图像。
3. 修复 `preload_models` 中启用 `use_sam_hq` 时未传入 `sam_hq_checkpoint` 参数的隐患。
4. 修复解析 `"类别名(logit)"` 时若类别名含左括号导致 `split('(')` 异常的边界问题。
5. 将 ROI 过滤框、阈值、设备等参数统一收敛至 `ModelConfig`。
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps

from semantic_map.config import ModelConfig


def exif_transpose(img: Image.Image) -> Image.Image:
    """根据图像 EXIF 方向标签（Tag 274）纠正旋转与镜像。

    在旧版本 Pillow 不支持 `ImageOps.exif_transpose` 时作为回退实现。
    """
    if img is None:
        return img

    exif_orientation_tag = 274
    if hasattr(img, "_getexif"):
        exif_data = img._getexif()
        if isinstance(exif_data, dict) and exif_orientation_tag in exif_data:
            orientation = exif_data[exif_orientation_tag]
            if orientation == 2:
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
            elif orientation == 3:
                img = img.rotate(180)
            elif orientation == 4:
                img = img.rotate(180).transpose(Image.FLIP_LEFT_RIGHT)
            elif orientation == 5:
                img = img.rotate(-90, expand=True).transpose(Image.FLIP_LEFT_RIGHT)
            elif orientation == 6:
                img = img.rotate(-90, expand=True)
            elif orientation == 7:
                img = img.rotate(90, expand=True).transpose(Image.FLIP_LEFT_RIGHT)
            elif orientation == 8:
                img = img.rotate(90, expand=True)
    return img


def load_image_with_exif(
    image_path: str, mode: str = "RGB"
) -> Tuple[np.ndarray, Image.Image]:
    """加载图像并自动应用 EXIF 方向校正，同时返回 RGB NumPy 数组与 PIL 对象。

    Args:
        image_path: 输入图像路径。
        mode: 目标颜色空间，默认为 `"RGB"`。

    Returns:
        (image_rgb_np, image_pil): 形状为 (H, W, 3) 的 uint8 RGB 数组及对应 PIL.Image。
    """
    with Image.open(image_path) as img:
        if hasattr(ImageOps, "exif_transpose"):
            raw_img = ImageOps.exif_transpose(img)
        else:
            raw_img = exif_transpose(img)
        converted = raw_img.convert(mode)
    return np.array(converted), converted


def is_box_in_roi(
    box_xyxy: Sequence[float], roi_xyxy: Tuple[int, int, int, int]
) -> bool:
    """判断检测框中心点是否位于给定的有效 ROI 区域内。

    用于过滤鱼眼图像边缘强畸变区域及机器人自身结构造成的误检。

    Args:
        box_xyxy: 检测框坐标 `[x0, y0, x1, y1]`。
        roi_xyxy: 有效区域 `(rx0, ry0, rx1, ry1)`。

    Returns:
        若检测框中心落入 ROI 内返回 True，否则返回 False。
    """
    x0, y0, x1, y1 = box_xyxy
    cx = (x0 + x1) * 0.5
    cy = (y0 + y1) * 0.5
    rx0, ry0, rx1, ry1 = roi_xyxy
    return (rx0 <= cx <= rx1) and (ry0 <= cy <= ry1)


def parse_phrase_label(label: str) -> Tuple[str, Optional[float]]:
    """从 GroundingDINO 输出的 `"类别名(置信度)"` 字符串中稳健解析类别名与得分。

    Args:
        label: 形如 `"red fire box(0.72)"` 或纯类别名 `"chair"` 的字符串。

    Returns:
        (class_name, logit): 去除空白后的类别名及浮点置信度（无括号时为 None）。
    """
    text = label.strip()
    if text.endswith(")") and "(" in text:
        name_part, logit_part = text.rsplit("(", 1)
        try:
            return name_part.strip(), float(logit_part[:-1])
        except ValueError:
            # 括号内不是合法浮点数时按完整类别名返回
            return text, None
    return text, None


def downsample_grayscale_mask(
    mask_np: np.ndarray, scale: float = 0.5, method: str = "nearest"
) -> np.ndarray:
    """对单通道语义灰度掩码进行缩放下采样。

    注意：离散类别掩码默认推荐使用 `"nearest"`（最近邻插值），避免线性/双三次插值
    在物体边缘产生不存在的中间类别值；同时保留原始 `"area"/"linear"/"cubic"` 选项。

    Args:
        mask_np: 单通道 uint8 语义掩码，形状 (H, W)。
        scale: 缩放比例，取值区间 (0, 1]。
        method: 插值方法，支持 `"nearest"` / `"area"` / `"linear"` / `"cubic"`。

    Returns:
        下采样后的单通道 uint8 掩码。
    """
    h, w = mask_np.shape[:2]
    new_size = (max(1, int(w * scale)), max(1, int(h * scale)))
    inter_map = {
        "nearest": cv2.INTER_NEAREST,
        "area": cv2.INTER_AREA,
        "linear": cv2.INTER_LINEAR,
        "cubic": cv2.INTER_CUBIC,
    }
    if method not in inter_map:
        raise ValueError(f"不支持的插值方式 '{method}'，可选: {list(inter_map.keys())}")
    return cv2.resize(mask_np, new_size, interpolation=inter_map[method])


def _get_tab20c_palette() -> Tuple[List[Tuple[int, int, int]], List[Tuple[int, int, int]]]:
    """生成与 matplotlib `tab20c` 一致的 RGB 与 BGR 离散调色板。"""
    import matplotlib.pyplot as plt

    cmap = plt.get_cmap("tab20c")
    colors_rgb = [
        (int(255 * r), int(255 * g), int(255 * b)) for r, g, b in cmap.colors
    ]
    colors_bgr = [(b, g, r) for (r, g, b) in colors_rgb]
    return colors_rgb, colors_bgr


def save_mask_data(
    output_dir: str,
    mask_list: Sequence[np.ndarray],
    label_list: Sequence[str],
    name_to_value: Dict[str, int],
    img_raw_rgb: np.ndarray,
    frame_id: str | int,
    side: str = "left",
) -> np.ndarray:
    """将单帧多目标 bool 掩码合成为单通道语义标签图，并保存灰度图、伪彩图、原图与图例。

    保存目录布局：
    - `<output_dir>/<side>/mask/<frame_id>.png`       ：单通道 uint8 语义标签图
    - `<output_dir>/<side>/mask_color/<frame_id>.png` ：BGR 伪彩色可视化掩码
    - `<output_dir>/<side>/raw_img/<frame_id>.jpg`    ：对应的原始 RGB 图像
    - `<output_dir>/legend.json`                      ：类别名、数值与颜色对照表

    Args:
        output_dir: 掩码输出根目录。
        mask_list: 长度为 N 的布尔掩码序列（支持 torch.Tensor 或 np.ndarray，单元素形状 (1, H, W) 或 (H, W)）。
        label_list: 长度为 N 的标签字符串列表，形如 `"chair(0.65)"`。
        name_to_value: 类别名到离散标签值的映射字典。
        img_raw_rgb: 原始 RGB 图像（PIL.Image 或 (H, W, 3) uint8 数组）。
        frame_id: 当前帧标识（通常为里程计时间戳）。
        side: 相机侧别标识（`"left"` 或 `"right"`）。

    Returns:
        mask_img: 合成后的单通道 uint8 语义标签图，形状 (H, W)。
    """
    img_rgb_np = np.asarray(img_raw_rgb, dtype=np.uint8)
    h, w = img_rgb_np.shape[:2]
    mask_img = np.zeros((h, w), dtype=np.uint8)

    for mask, lbl in zip(mask_list, label_list):
        name, _ = parse_phrase_label(lbl)
        if name not in name_to_value:
            # GroundingDINO 偶发输出多词拼接短语（如 "cabinet desk"），跳过未定义标签
            print(f"[GroundedSAM] 警告：标签 '{name}' 未在类别字典中定义（原始输出: {lbl}），已跳过。")
            continue

        val = int(name_to_value[name])
        if hasattr(mask, "detach"):
            mask_np = mask.detach().cpu().numpy()
        else:
            mask_np = np.asarray(mask)

        # 兼容 (1, H, W) 与 (H, W) 两种掩码维度
        if mask_np.ndim == 3:
            mask_np = mask_np[0]
        mask_img[mask_np.astype(bool)] = val

    colors_rgb, colors_bgr = _get_tab20c_palette()

    # 生成伪彩色语义图以便肉眼调试检查
    colored_mask = np.zeros((h, w, 3), dtype=np.uint8)
    for _, val in name_to_value.items():
        if val < len(colors_bgr):
            colored_mask[mask_img == val] = colors_bgr[val]

    root_dir = Path(output_dir)
    color_mask_dir = root_dir / side / "mask_color"
    raw_img_dir = root_dir / side / "raw_img"
    gray_mask_dir = root_dir / side / "mask"
    color_mask_dir.mkdir(parents=True, exist_ok=True)
    raw_img_dir.mkdir(parents=True, exist_ok=True)
    gray_mask_dir.mkdir(parents=True, exist_ok=True)

    frame_str = str(frame_id)
    img_bgr = cv2.cvtColor(img_rgb_np, cv2.COLOR_RGB2BGR)
    cv2.imwrite(str(raw_img_dir / f"{frame_str}.jpg"), img_bgr)
    cv2.imwrite(str(color_mask_dir / f"{frame_str}.png"), colored_mask)
    Image.fromarray(mask_img).save(str(gray_mask_dir / f"{frame_str}.png"))

    # 仅在图例文件尚不存在时写入一次，避免每帧重复磁盘写入
    legend_path = root_dir / "legend.json"
    if not legend_path.exists():
        legend_json = [
            {
                "name": name,
                "value": int(val),
                "color_rgb": list(colors_rgb[val]),
                "color_bgr": list(colors_bgr[val]),
            }
            for name, val in name_to_value.items()
            if val < len(colors_rgb)
        ]
        legend_path.write_text(
            json.dumps(legend_json, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    return mask_img


def _inject_third_party_paths(third_party_root: Optional[str]) -> None:
    """当第三方仓库未通过 pip 安装时，将其路径加入 sys.path 以便导入。"""
    if not third_party_root:
        return
    root = Path(third_party_root).resolve()
    for sub in (root, root / "GroundingDINO", root / "segment_anything"):
        sub_str = str(sub)
        if sub.exists() and sub_str not in sys.path:
            sys.path.insert(0, sub_str)


class GroundedSAMSegmenter:
    """GroundingDINO + SAM 联合推理封装类。

    负责模型一次加载常驻显存，以及单帧图像的开放词汇检测、ROI 过滤、
    像素级掩码预测和结果落盘。
    """

    def __init__(self, model_cfg: ModelConfig) -> None:
        """初始化并预加载 GroundingDINO 与 SAM 模型。

        Args:
            model_cfg: 模型路径、阈值、ROI 与运行设备配置。
        """
        self.cfg = model_cfg
        _inject_third_party_paths(model_cfg.third_party_root)

        import torch
        import groundingdino.datasets.transforms as dino_transforms
        from groundingdino.models import build_model
        from groundingdino.util.slconfig import SLConfig
        from groundingdino.util.utils import clean_state_dict, get_phrases_from_posmap
        from segment_anything import (
            SamPredictor,
            sam_hq_model_registry,
            sam_model_registry,
        )

        self._torch = torch
        self._get_phrases_from_posmap = get_phrases_from_posmap
        self._transform = dino_transforms.Compose(
            [
                dino_transforms.RandomResize([800], max_size=1333),
                dino_transforms.ToTensor(),
                dino_transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

        # 解析推理设备
        if model_cfg.device == "auto":
            self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(model_cfg.device)
        print(f"[GroundedSAM] 使用推理设备: {self.device}")

        # 1) 加载 GroundingDINO
        dino_args = SLConfig.fromfile(model_cfg.dino_config)
        dino_args.device = str(self.device)
        self.dino_model = build_model(dino_args)
        checkpoint = torch.load(model_cfg.dino_checkpoint, map_location="cpu")
        load_res = self.dino_model.load_state_dict(
            clean_state_dict(checkpoint["model"]), strict=False
        )
        print(f"[GroundedSAM] GroundingDINO 权重加载状态: {load_res}")
        self.dino_model.eval()
        self.dino_model.to(self.device)

        # 2) 加载 SAM / SAM-HQ 预测器
        if model_cfg.use_sam_hq:
            if not model_cfg.sam_hq_checkpoint:
                raise ValueError("启用 use_sam_hq=True 时必须指定 sam_hq_checkpoint 路径")
            sam_model = sam_hq_model_registry[model_cfg.sam_version](
                checkpoint=model_cfg.sam_hq_checkpoint
            ).to(self.device)
        else:
            sam_model = sam_model_registry[model_cfg.sam_version](
                checkpoint=model_cfg.sam_checkpoint
            ).to(self.device)
        self.sam_predictor = SamPredictor(sam_model)

    def _run_grounding_dino(
        self,
        image_tensor,
        caption: str,
        with_logits: bool = True,
    ) -> Tuple["torch.Tensor", List[str]]:
        """运行 GroundingDINO 获取归一化中心宽高框（cx, cy, w, h）与类别短语。"""
        torch = self._torch
        clean_caption = caption.lower().strip()
        if not clean_caption.endswith("."):
            clean_caption = clean_caption + "."

        image_tensor = image_tensor.to(self.device)
        with torch.no_grad():
            outputs = self.dino_model(image_tensor[None], captions=[clean_caption])

        logits = outputs["pred_logits"].cpu().sigmoid()[0]  # (nq, 256)
        boxes = outputs["pred_boxes"].cpu()[0]  # (nq, 4)

        # 按检测框置信度阈值过滤候选框
        filt_mask = logits.max(dim=1)[0] > self.cfg.box_threshold
        logits_filt = logits[filt_mask]
        boxes_filt = boxes[filt_mask]

        # 解码每个框对应的文本短语
        tokenizer = self.dino_model.tokenizer
        tokenized = tokenizer(clean_caption)
        pred_phrases: List[str] = []
        for logit in logits_filt:
            phrase = self._get_phrases_from_posmap(
                logit > self.cfg.text_threshold, tokenized, tokenizer
            )
            if with_logits:
                pred_phrases.append(f"{phrase}({logit.max().item():.2f})")
            else:
                pred_phrases.append(phrase)

        return boxes_filt, pred_phrases

    def segment_image(
        self,
        image_path: str,
        mask_output_dir: str,
        text_prompt: str,
        name_to_value: Dict[str, int],
        frame_id: str | int,
        side: str = "left",
        verbose: bool = False,
    ) -> Optional[np.ndarray]:
        """对单张图像执行“开放词汇检测 → ROI 过滤 → SAM 分割 → 掩码落盘”全流程。

        Args:
            image_path: 输入图像文件路径。
            mask_output_dir: 掩码缓存输出根目录。
            text_prompt: 英文句点分隔的开放词汇提示词。
            name_to_value: 类别名到离散标签值的映射字典。
            frame_id: 当前帧 ID（通常为时间戳）。
            side: 相机侧别标识（`"left"` 或 `"right"`）。
            verbose: 是否打印各阶段耗时日志。

        Returns:
            mask_img: 单通道 uint8 语义标签图 (H, W)；若当前帧无有效目标则返回 None。
        """
        torch = self._torch
        os.makedirs(mask_output_dir, exist_ok=True)
        image_id = Path(image_path).stem

        # 1) 单次读取并应用 EXIF 旋转校正，确保 DINO 与 SAM 看到完全一致的像素坐标系
        t0 = time.time()
        image_rgb_np, image_pil = load_image_with_exif(image_path, mode="RGB")
        image_tensor, _ = self._transform(image_pil, None)

        # 2) GroundingDINO 开集目标检测
        boxes_filt, pred_phrases = self._run_grounding_dino(image_tensor, text_prompt)
        t1 = time.time()

        if boxes_filt.numel() == 0:
            if verbose:
                print(f"[{image_id}] 未检测到候选框，跳过 SAM。")
            return None

        # 3) 将归一化 (cx, cy, w, h) 转换为原图像素坐标 (x0, y0, x1, y1)
        h, w = image_rgb_np.shape[:2]
        scale_tensor = torch.tensor([w, h, w, h], dtype=boxes_filt.dtype)
        boxes_xyxy = boxes_filt.clone() * scale_tensor
        boxes_xyxy[:, :2] -= boxes_xyxy[:, 2:] * 0.5
        boxes_xyxy[:, 2:] += boxes_xyxy[:, :2]

        # 4) 在送入 SAM 图像编码器之前先按 ROI 过滤（若无有效框可直接跳过沉重的 set_image）
        if self.cfg.roi is not None:
            keep_indices = [
                idx
                for idx, box in enumerate(boxes_xyxy.numpy())
                if is_box_in_roi(box, self.cfg.roi)
            ]
            if not keep_indices:
                if verbose:
                    print(f"[{image_id}] 候选框均位于 ROI 之外，跳过 SAM。")
                return None
            boxes_xyxy = boxes_xyxy[keep_indices]
            pred_phrases = [pred_phrases[idx] for idx in keep_indices]

        # 5) SAM 提取图像特征并根据框提示生成像素级掩码
        self.sam_predictor.set_image(image_rgb_np)
        transformed_boxes = self.sam_predictor.transform.apply_boxes_torch(
            boxes_xyxy, image_rgb_np.shape[:2]
        ).to(self.device)

        masks, _, _ = self.sam_predictor.predict_torch(
            point_coords=None,
            point_labels=None,
            boxes=transformed_boxes,
            multimask_output=False,
        )
        t2 = time.time()

        # 6) 合并单通道语义掩码并落盘
        mask_img = save_mask_data(
            output_dir=mask_output_dir,
            mask_list=masks,
            label_list=pred_phrases,
            name_to_value=name_to_value,
            img_raw_rgb=image_rgb_np,
            frame_id=frame_id,
            side=side,
        )

        if verbose:
            print(
                f"[{image_id}] DINO: {t1 - t0:.3f}s | SAM: {t2 - t1:.3f}s | "
                f"保留目标数: {len(pred_phrases)}"
            )
        return mask_img
