"""兼容 OpenAI API 协议的本地/云端 LLM 与 VLM 客户端封装。

整理自原始 `util/llm.py`，主要改进：
1. 复用同一个 `OpenAI` 客户端连接实例，避免每次调用重复创建 HTTP 会话；
2. 修正多模态视觉接口 `image_url` 字段为标准 OpenAI 协议结构 `{"url": "data:image/png;base64,..."}`；
3. 支持通过 `timeout` 控制推理超时，兼容本地 Ollama（`http://localhost:11434/v1/`）及云端接口。
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Optional


class LLMClient:
    """纯文本大语言模型调用封装（用于将用户自然语言指令映射至语义类别）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        llm_model: str,
        timeout: Optional[float] = 60.0,
    ) -> None:
        from openai import OpenAI

        self.base_url = base_url
        self.api_key = api_key
        self.llm_model = llm_model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def __call__(self, prompt: str) -> str:
        """发送单轮文本提示词并返回模型回复文本。"""
        chat_completion = self._client.chat.completions.create(
            messages=[{"role": "user", "content": prompt}],
            model=self.llm_model,
        )
        content = chat_completion.choices[0].message.content
        return (content or "").strip()


class VLMClient:
    """多模态视觉语言模型调用封装（用于根据图像描述物体语义与场景属性）。"""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        vlm_model: str,
        timeout: Optional[float] = 90.0,
    ) -> None:
        from openai import OpenAI

        self.base_url = base_url
        self.api_key = api_key
        self.vlm_model = vlm_model
        self._client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)

    def __call__(self, prompt: str, image) -> str:
        """将 PIL 图像编码为 Base64 PNG 并结合文本提示词调用 VLM。

        Args:
            prompt: 面向图像的理解提问文本。
            image: `PIL.Image.Image` 图像对象。

        Returns:
            模型输出的文本描述。
        """
        buffered = BytesIO()
        image.save(buffered, format="PNG")
        image_b64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        chat_completion = self._client.chat.completions.create(
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{image_b64}"},
                        },
                    ],
                }
            ],
            model=self.vlm_model,
        )
        content = chat_completion.choices[0].message.content
        return (content or "").strip()
