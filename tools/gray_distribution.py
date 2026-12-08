#!/usr/bin/env python3
"""图像分块灰度分布分析与可视化工具（原 `util/gray_ana.py`）。

将灰度图按 `block_size x block_size` 划分为网格，在原图上标注每个块的 `[min-max]`
取值区间，并在右侧绘制块均值分布图，用于调试深度图或语义掩码的空间分布。
"""

from __future__ import annotations

import argparse
from typing import Optional

import cv2
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle


def analyze_gray_distribution(
    image_path: str,
    block_size: int = 100,
    output_path: Optional[str] = None,
    show_plot: bool = True,
) -> Optional[str]:
    """对灰度图像做分块统计并绘制对比分析图。

    Args:
        image_path: 输入图像路径。
        block_size: 分块边长（像素）。
        output_path: 若提供则保存分析图到该路径。
        show_plot: 是否弹出交互式窗口显示。

    Returns:
        若保存了分析图则返回输出路径，否则返回 None。
    """
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像，请检查路径: {image_path}")

    cmap = LinearSegmentedColormap.from_list("gray_cmap", ["black", "white"])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))

    ax1.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax1.set_title("Original Grayscale Image")
    ax1.axis("off")

    height, width = img.shape
    x_blocks = width // block_size
    y_blocks = height // block_size
    analysis_img = np.zeros_like(img)

    for y in range(y_blocks):
        for x in range(x_blocks):
            x_start = x * block_size
            y_start = y * block_size
            block = img[y_start : y_start + block_size, x_start : x_start + block_size]

            min_val = int(np.min(block))
            max_val = int(np.max(block))
            mean_val = float(np.mean(block))
            analysis_img[
                y_start : y_start + block_size, x_start : x_start + block_size
            ] = int(round(mean_val))

            rect = Rectangle(
                (x_start, y_start),
                block_size,
                block_size,
                linewidth=1,
                edgecolor="r",
                facecolor="none",
            )
            ax1.add_patch(rect)
            ax1.text(
                x_start + block_size // 2,
                y_start + block_size // 2,
                f"{min_val}-{max_val}",
                color="yellow",
                fontsize=8,
                ha="center",
                va="center",
            )

    im2 = ax2.imshow(analysis_img, cmap=cmap, vmin=0, vmax=255)
    ax2.set_title("Block Mean Distribution")
    ax2.axis("off")
    plt.colorbar(im2, ax=ax2, label="Mean Gray Value")

    if output_path:
        plt.savefig(output_path, dpi=300, bbox_inches="tight")
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="图像分块灰度分布分析工具")
    parser.add_argument("image_path", help="输入图像路径")
    parser.add_argument("--block-size", type=int, default=100, help="分析块边长（像素）")
    parser.add_argument("--output", type=str, default=None, help="可选：保存分析结果图像路径")
    parser.add_argument("--no-show", action="store_true", help="不弹出显示窗口")
    args = parser.parse_args()

    saved = analyze_gray_distribution(
        image_path=args.image_path,
        block_size=args.block_size,
        output_path=args.output,
        show_plot=not args.no_show,
    )
    if saved:
        print(f"分析结果已保存至: {saved}")


if __name__ == "__main__":
    main()
