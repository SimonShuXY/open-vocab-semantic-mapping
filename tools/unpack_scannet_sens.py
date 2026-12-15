#!/usr/bin/env python3
"""ScanNet `.sens` 原始二进制传感器流高速抽帧解包工具（纯 Python 零编译）。

背景：云盘中的 ScanNet 场景（如 `scene0000_00.sens`, 3.4 GB）默认以 v4 压缩流存储。
本脚本严格兼容 ScanNet 官方 SensorData v4 二进制格式，且针对 Colab / 远程服务器做了
**流式跳过优化**：当 `frame_idx % stride != 0` 时直接 `seek` 跳过字节块而不做 JPEG/zlib
解码，可将单场景 5000+ 帧按 `stride=10` 抽帧解包耗时压至 15–30 秒，并极大节省本地 SSD。

输出目录布局（可直接喂给 `ScanNetOnlineAdapter`）：
    <output_dir>/
    ├── color/0.jpg, 10.jpg, ...
    ├── depth/0.png, 10.png, ...          # 无损 16-bit PNG（单位：毫米）
    ├── pose/0.txt, 10.txt, ...           # 4x4 camera_to_world 矩阵
    └── intrinsic/
        ├── intrinsic_color.txt
        ├── intrinsic_depth.txt
        ├── extrinsic_color.txt
        └── extrinsic_depth.txt
"""

from __future__ import annotations

import argparse
import os
import struct
import zlib
from pathlib import Path
from typing import Dict, Optional

import cv2
import numpy as np

# ScanNet SensorData v4 压缩类型常量
COMPRESSION_TYPE_COLOR_RAW = 0
COMPRESSION_TYPE_COLOR_PNG = 1
COMPRESSION_TYPE_COLOR_JPEG = 2

COMPRESSION_TYPE_DEPTH_RAW = 0
COMPRESSION_TYPE_DEPTH_ZLIB_USHORT = 1


def _write_matrix_txt(path: Path, mat: np.ndarray) -> None:
    np.savetxt(str(path), mat.reshape(4, 4), fmt="%.6f")


def unpack_scannet_sens(
    sens_path: str,
    output_dir: str,
    frame_stride: int = 10,
    max_frames: Optional[int] = None,
    export_color: bool = True,
    export_depth: bool = True,
    export_poses: bool = True,
    export_intrinsics: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """流式解包 ScanNet v4 `.sens` 文件至标准 `color/depth/pose/intrinsic` 目录。

    Args:
        sens_path: 输入 `.sens` 文件路径。
        output_dir: 输出场景根目录（通常与 `.ply`/`.aggregation.json` 所在目录一致或指向 `/content/data/...`）。
        frame_stride: 抽帧步长（默认 10，每 10 帧导出 1 帧，跳过帧零解码直接 seek）。
        max_frames: 可选最大导出帧数上限；None 表示遍历到序列末尾。
        export_color, export_depth, export_poses, export_intrinsics: 各模态导出开关。
        verbose: 是否打印进度摘要。

    Returns:
        包含总帧数、实际导出帧数、图像分辨率与 `depth_shift` 的元信息字典。
    """
    sens_file = Path(sens_path)
    if not sens_file.is_file():
        raise FileNotFoundError(f"ScanNet .sens 文件不存在: {sens_path}")

    out_root = Path(output_dir)
    color_dir = out_root / "color"
    depth_dir = out_root / "depth"
    pose_dir = out_root / "pose"
    intr_dir = out_root / "intrinsic"

    if export_color:
        color_dir.mkdir(parents=True, exist_ok=True)
    if export_depth:
        depth_dir.mkdir(parents=True, exist_ok=True)
    if export_poses:
        pose_dir.mkdir(parents=True, exist_ok=True)
    if export_intrinsics:
        intr_dir.mkdir(parents=True, exist_ok=True)

    stride = max(1, int(frame_stride))
    exported_count = 0

    with open(sens_file, "rb") as f:
        version = struct.unpack("<I", f.read(4))[0]
        if version != 4:
            raise ValueError(f"仅支持 ScanNet SensorData v4 格式，当前文件版本: {version}")

        strlen = struct.unpack("<Q", f.read(8))[0]
        sensor_name = f.read(strlen).decode("utf-8", errors="ignore")

        intrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4)
        extrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4)
        intrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4)
        extrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4)

        color_comp_type = struct.unpack("<i", f.read(4))[0]
        depth_comp_type = struct.unpack("<i", f.read(4))[0]
        color_w, color_h = struct.unpack("<II", f.read(8))
        depth_w, depth_h = struct.unpack("<II", f.read(8))
        depth_shift = struct.unpack("<f", f.read(4))[0]
        num_frames = struct.unpack("<Q", f.read(8))[0]

        if export_intrinsics:
            _write_matrix_txt(intr_dir / "intrinsic_color.txt", intrinsic_color)
            _write_matrix_txt(intr_dir / "intrinsic_depth.txt", intrinsic_depth)
            _write_matrix_txt(intr_dir / "extrinsic_color.txt", extrinsic_color)
            _write_matrix_txt(intr_dir / "extrinsic_depth.txt", extrinsic_depth)

        if verbose:
            print(
                f"[UnpackSens] {sens_file.name} | sensor={sensor_name} | "
                f"color={color_w}x{color_h} | depth={depth_w}x{depth_h} | "
                f"total_frames={num_frames} | stride={stride}"
            )

        for idx in range(num_frames):
            if max_frames is not None and exported_count >= max_frames:
                break

            pose_bytes = f.read(64)
            if len(pose_bytes) < 64:
                break
            header_bytes = f.read(32)
            if len(header_bytes) < 32:
                break
            _ts_color, _ts_depth, color_size, depth_size = struct.unpack("<QQQQ", header_bytes)

            # 非抽样帧直接 seek 跳过，大幅提升大体积 .sens 解包速度
            if idx % stride != 0:
                f.seek(color_size + depth_size, os.SEEK_CUR)
                continue

            color_bytes = f.read(color_size)
            depth_bytes = f.read(depth_size)
            pose = np.frombuffer(pose_bytes, dtype=np.float32).reshape(4, 4)

            # 过滤包含 NaN/Inf 的坏位姿帧，保持 color/depth/pose 严格对齐
            if not np.all(np.isfinite(pose)):
                continue

            if export_poses:
                _write_matrix_txt(pose_dir / f"{idx}.txt", pose)

            if export_color:
                if color_comp_type == COMPRESSION_TYPE_COLOR_JPEG:
                    (color_dir / f"{idx}.jpg").write_bytes(color_bytes)
                elif color_comp_type == COMPRESSION_TYPE_COLOR_PNG:
                    (color_dir / f"{idx}.png").write_bytes(color_bytes)
                elif color_comp_type == COMPRESSION_TYPE_COLOR_RAW:
                    raw_rgb = np.frombuffer(color_bytes, dtype=np.uint8).reshape(color_h, color_w, 3)
                    cv2.imwrite(str(color_dir / f"{idx}.jpg"), cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR))
                else:
                    raise ValueError(f"不支持的彩色压缩编码类型: {color_comp_type}")

            if export_depth:
                if depth_comp_type == COMPRESSION_TYPE_DEPTH_ZLIB_USHORT:
                    depth_raw = zlib.decompress(depth_bytes)
                    depth_u16 = np.frombuffer(depth_raw, dtype=np.uint16).reshape(depth_h, depth_w)
                elif depth_comp_type == COMPRESSION_TYPE_DEPTH_RAW:
                    depth_u16 = np.frombuffer(depth_bytes, dtype=np.uint16).reshape(depth_h, depth_w)
                else:
                    raise ValueError(f"不支持的深度压缩编码类型: {depth_comp_type}")
                cv2.imwrite(str(depth_dir / f"{idx}.png"), depth_u16)

            exported_count += 1
            if verbose and exported_count % 100 == 0:
                print(f"  已导出 {exported_count} 帧 (当前扫描至 frame {idx}/{num_frames})")

    meta = {
        "sens_path": str(sens_file),
        "output_dir": str(out_root),
        "sensor_name": sensor_name,
        "color_size": [int(color_w), int(color_h)],
        "depth_size": [int(depth_w), int(depth_h)],
        "depth_shift": float(depth_shift),
        "total_frames": int(num_frames),
        "exported_frames": int(exported_count),
        "frame_stride": int(stride),
    }
    if verbose:
        print(f"[UnpackSens] 完成！共导出 {exported_count} 帧至 {out_root}")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(
        description="高速抽帧解包 ScanNet v4 .sens 传感器流文件（兼容 Colab 本地高速盘）"
    )
    parser.add_argument("--sens-path", type=str, required=True, help="输入 .sens 文件路径")
    parser.add_argument("--output-dir", type=str, required=True, help="输出场景目录路径")
    parser.add_argument("--stride", type=int, default=10, help="抽帧步长（默认每 10 帧导 1 帧）")
    parser.add_argument("--max-frames", type=int, default=None, help="可选：最大导出帧数")
    args = parser.parse_args()

    unpack_scannet_sens(
        sens_path=args.sens_path,
        output_dir=args.output_dir,
        frame_stride=args.stride,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
