#!/usr/bin/env python3
"""语义标签值与 `tab20c` 伪彩色 RGB 对照表可视化工具（原 `util/color_val.py`）。

用于核对语义灰度掩码标签值（0–19）与生成的伪彩色图之间的颜色映射关系。
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def visualize_tab20c_colormap() -> None:
    """绘制 matplotlib `tab20c` 离散色卡，并标注每个离散值及其 0–255 RGB 数值。"""
    cmap = plt.get_cmap("tab20c")
    colors = cmap.colors

    fig, ax = plt.subplots(figsize=(12, 4))
    fig.suptitle('Matplotlib "tab20c" Semantic Label Colormap', fontsize=14, y=0.95)

    for i, color in enumerate(colors):
        rect = plt.Rectangle((i, 0), 1, 1, color=color)
        ax.add_patch(rect)

        rgb_255 = tuple(int(255 * c) for c in color)
        ax.text(
            i + 0.5,
            0.5,
            f"val={i}\nRGB=\n{rgb_255}",
            ha="center",
            va="center",
            color="black" if i % 2 == 0 else "white",
            fontsize=8,
            bbox=dict(facecolor="gray", alpha=0.2),
        )

    ax.set_xlim(0, len(colors))
    ax.set_ylim(0, 1)
    ax.set_xticks(np.arange(len(colors)) + 0.5)
    ax.set_xticklabels(range(len(colors)))
    ax.set_yticks([])
    ax.set_xlabel("Semantic Value (0–19)", fontsize=12)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    visualize_tab20c_colormap()
