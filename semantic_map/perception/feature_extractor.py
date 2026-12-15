"""多模态视觉与文本嵌入提取统一接口（CLIP / SigLIP + DINOv2 + Mock 后端）。

用于路线 A 阶段 A3（物体/房间节点多模态特征聚合）与阶段 A5（开放词汇文本检索、
以图搜物与属性匹配）。所有输出向量均经过 L2 归一化，便于直接通过点积计算余弦相似度。
"""

from __future__ import annotations

import hashlib
import re
from abc import ABC, abstractmethod
from typing import Dict

import cv2
import numpy as np


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """对一维或二维浮点特征向量做安全 L2 归一化。"""
    arr = np.asarray(vec, dtype=np.float32)
    norm = np.linalg.norm(arr, axis=-1, keepdims=True)
    return arr / np.where(norm > 1e-8, norm, 1.0)


class BaseFeatureExtractor(ABC):
    """多模态特征提取统一抽象接口。"""

    clip_dim: int
    dino_dim: int

    @abstractmethod
    def encode_image_clip(self, image_rgb: np.ndarray) -> np.ndarray:
        """提取 RGB 裁剪图的 CLIP/SigLIP 语义视觉向量（L2 归一化）。"""

    @abstractmethod
    def encode_text_clip(self, text: str) -> np.ndarray:
        """提取自然语言文本的 CLIP/SigLIP 语义向量（与 `encode_image_clip` 同空间）。"""

    @abstractmethod
    def encode_image_dino(self, image_rgb: np.ndarray) -> np.ndarray:
        """提取 RGB 裁剪图的 DINOv2 细粒度视觉外观向量（用于以图搜物）。"""


class DeterministicMockFeatureExtractor(BaseFeatureExtractor):
    """无 GPU 轻量确定性特征后端（基于词袋哈希 + 颜色空间直方图）。

    用于单元测试与离线 CI：保证相同类别词/相似颜色裁剪图具有高余弦相似度，
    便于在无大模型权重环境下完整验证 Stage A3 融合与 Stage A5 混合检索排序。
    """

    def __init__(self, clip_dim: int = 128, dino_dim: int = 64) -> None:
        self.clip_dim = clip_dim
        self.dino_dim = dino_dim

    def _hash_token(self, token: str, dim: int) -> int:
        digest = hashlib.md5(token.encode("utf-8")).hexdigest()
        return int(digest[:8], 16) % dim

    def _color_signature(self, image_rgb: np.ndarray, dim: int) -> np.ndarray:
        """提取 RGB 三通道均色与分箱直方图特征，区分红/蓝/木/黑等外观属性。"""
        small = cv2.resize(image_rgb, (16, 16), interpolation=cv2.INTER_AREA)
        vec = np.zeros(dim, dtype=np.float32)
        for ch in range(3):
            hist, _ = np.histogram(small[:, :, ch], bins=8, range=(0, 256))
            vec[ch * 8 : (ch + 1) * 8] = hist.astype(np.float32)
        mean_rgb = small.mean(axis=(0, 1))
        # 注入颜色关键词语义锚点（让 "red" 与红色图像在 Mock 空间产生对齐）
        if mean_rgb[0] > 150 and mean_rgb[1] < 90:
            vec[self._hash_token("red", dim)] += 12.0
        elif mean_rgb[2] > 140 and mean_rgb[0] < 90:
            vec[self._hash_token("blue", dim)] += 12.0
        elif mean_rgb.mean() < 75:
            vec[self._hash_token("black", dim)] += 12.0
        elif mean_rgb[0] > 130 and mean_rgb[1] > 90 and mean_rgb[2] < 90:
            vec[self._hash_token("wooden", dim)] += 12.0
        return l2_normalize(vec)

    def encode_image_clip(self, image_rgb: np.ndarray) -> np.ndarray:
        return self._color_signature(image_rgb, self.clip_dim)

    def encode_text_clip(self, text: str) -> np.ndarray:
        tokens = re.findall(r"[a-z0-9]+", text.lower())
        vec = np.zeros(self.clip_dim, dtype=np.float32)
        for tok in tokens:
            if tok in {"the", "a", "an", "is", "of", "to", "in", "on", "at"}:
                continue
            vec[self._hash_token(tok, self.clip_dim)] += 1.0
        return l2_normalize(vec)

    def encode_image_dino(self, image_rgb: np.ndarray) -> np.ndarray:
        return self._color_signature(image_rgb, self.dino_dim)


class SigLIPDinoExtractor(BaseFeatureExtractor):
    """基于 HuggingFace `transformers` 的 SigLIP + DINOv2 多模态特征提取器。"""

    def __init__(
        self,
        clip_model_name: str = "google/siglip-base-patch16-384",
        dino_model_name: str = "facebook/dinov2-base",
        device: str = "auto",
    ) -> None:
        import torch
        from transformers import AutoImageProcessor, AutoModel, AutoProcessor

        self._torch = torch
        self.device = (
            ("cuda:0" if torch.cuda.is_available() else "cpu")
            if device == "auto"
            else device
        )

        self.clip_processor = AutoProcessor.from_pretrained(clip_model_name)
        self.clip_model = AutoModel.from_pretrained(clip_model_name).to(self.device)
        self.clip_model.eval()

        self.dino_processor = AutoImageProcessor.from_pretrained(dino_model_name)
        self.dino_model = AutoModel.from_pretrained(dino_model_name).to(self.device)
        self.dino_model.eval()

        self.clip_dim = int(getattr(self.clip_model.config, "projection_dim", 768))
        self.dino_dim = int(getattr(self.dino_model.config, "hidden_size", 768))

    @staticmethod
    def _extract_feature_tensor(out):
        """兼容不同版本 transformers 返回 Tensor 或 BaseModelOutputWithPooling。"""
        if hasattr(out, "pooler_output") and out.pooler_output is not None:
            return out.pooler_output
        if hasattr(out, "last_hidden_state"):
            return out.last_hidden_state[:, 0, :]
        return out

    def encode_image_clip(self, image_rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        inputs = self.clip_processor(
            images=Image.fromarray(image_rgb), return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            raw = self.clip_model.get_image_features(**inputs)
            feats = self._extract_feature_tensor(raw)[0].detach().cpu().numpy()
        return l2_normalize(feats)

    def encode_text_clip(self, text: str) -> np.ndarray:
        torch = self._torch
        inputs = self.clip_processor(
            text=[text], padding="max_length", truncation=True, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            raw = self.clip_model.get_text_features(**inputs)
            feats = self._extract_feature_tensor(raw)[0].detach().cpu().numpy()
        return l2_normalize(feats)

    def encode_image_dino(self, image_rgb: np.ndarray) -> np.ndarray:
        from PIL import Image

        torch = self._torch
        inputs = self.dino_processor(
            images=Image.fromarray(image_rgb), return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            out = self.dino_model(**inputs)
            cls_feat = out.last_hidden_state[:, 0, :][0].cpu().numpy()
        return l2_normalize(cls_feat)


def create_feature_extractor(perception_cfg: Dict[str, object]) -> BaseFeatureExtractor:
    """根据配置实例化多模态特征提取器。"""
    backend = str(perception_cfg.get("feature_backend", "mock")).lower()
    if backend == "mock":
        return DeterministicMockFeatureExtractor()
    if backend == "siglip_dinov2":
        return SigLIPDinoExtractor(
            clip_model_name=str(
                perception_cfg.get("clip_model_name", "google/siglip-base-patch16-384")
            ),
            dino_model_name=str(
                perception_cfg.get("dino_model_name", "facebook/dinov2-base")
            ),
            device=str(perception_cfg.get("device", "auto")),
        )
    raise ValueError(f"暂不支持的特征后端 '{backend}'，可选: mock, siglip_dinov2")
