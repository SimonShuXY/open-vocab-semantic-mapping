#!/usr/bin/env python3
"""语义灰度掩码 PNG 像素值范围检查工具（原 `util/check_gray_range.py`）。

支持检查单张 PNG 掩码或批量扫描整个掩码目录，快速确认语义标签值是否越界或损坏。
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

import cv2
import numpy as np


def get_gray_range_for_folder(folder_path: str) -> Dict[str, object]:
    """遍历目录中所有 PNG 掩码图像，统计单图及全局最小/最大灰度值。"""
    results: Dict[str, object] = {
        "images": {},
        "overall_min": 255,
        "overall_max": 0,
        "file_count": 0,
    }

    png_extensions = (".png", ".PNG")
    for filename in sorted(os.listdir(folder_path)):
        if not filename.endswith(png_extensions):
            continue

        filepath = os.path.join(folder_path, filename)
        img = cv2.imread(filepath, cv2.IMREAD_GRAYSCALE)
        if img is None:
            print(f"[CheckGray] 警告：无法读取图像 {filename}，可能已损坏。")
            continue

        current_min = int(np.min(img))
        current_max = int(np.max(img))
        results["images"][filename] = {"min": current_min, "max": current_max}
        results["overall_min"] = min(int(results["overall_min"]), current_min)
        results["overall_max"] = max(int(results["overall_max"]), current_max)
        results["file_count"] = int(results["file_count"]) + 1

    if results["file_count"] == 0:
        results["overall_min"] = None
        results["overall_max"] = None
    return results


def get_image_gray_range(image_path: str) -> Dict[str, object]:
    """获取单张灰度掩码图像的像素动态范围、尺寸与数据类型。"""
    img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"无法读取图像文件: {image_path}")

    return {
        "filename": image_path,
        "min": int(np.min(img)),
        "max": int(np.max(img)),
        "unique_values": np.unique(img).tolist(),
        "shape": img.shape,
        "dtype": str(img.dtype),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="检查单张或目录内 PNG 灰度掩码的标签范围")
    parser.add_argument("target", help="PNG 图像路径或包含 PNG 的文件夹路径")
    parser.add_argument(
        "--verbose", action="store_true", help="目录模式下打印每张图片的详细统计"
    )
    args = parser.parse_args()

    if os.path.isdir(args.target):
        stats = get_gray_range_for_folder(args.target)
        print("\n=== 目录灰度范围统计结果 ===")
        print(f"总图像数量: {stats['file_count']}")
        print(f"整体灰度范围: [{stats['overall_min']}, {stats['overall_max']}]")
        if args.verbose:
            for fname, vals in stats["images"].items():
                print(f"  {fname}: min={vals['min']}, max={vals['max']}")
    elif os.path.isfile(args.target):
        info = get_image_gray_range(args.target)
        print("\n=== 单图灰度范围统计结果 ===")
        print(f"文件路径: {info['filename']}")
        print(f"图像尺寸: {info['shape'][1]}x{info['shape'][0]} (宽x高)")
        print(f"数据类型: {info['dtype']}")
        print(f"灰度范围: [{info['min']}, {info['max']}]")
        print(f"包含标签值: {info['unique_values']}")
    else:
        print(f"错误：路径不存在 -> {args.target}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
