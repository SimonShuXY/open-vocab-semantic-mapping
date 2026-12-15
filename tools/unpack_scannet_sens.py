#!/usr/bin/env python3
"""纯 Python 3 ScanNet v2 `.sens` 二进制流高速抽帧解包工具。

背景：
    ScanNet 官方 `SensReader` 默认基于旧版 Python 2，在 Colab / Python 3.10+ 上运行不便；
    且单个 `.sens`（如 `scene0000_00.sens`, 3.4 GB）包含 5000+ 帧，全量解压既慢又占盘。
    本脚本直接解析 ScanNet `.sens` v4 二进制格式，对跳过帧采用 `file.seek()` 零解码快进，
    对保留帧直接写出原始 JPEG 字节流与 zlib 解压后的 16-bit 深度 PNG，通常可在 3~8 秒内
    完成单场景关键帧解包。

输出标准目录结构（与 `ScanNetAdapter` 100% 对齐）：
    <output_dir>/
    ├── color/<frame_id>.jpg
    ├── depth/<frame_id>.png
    ├── pose/<frame_id>.txt
    └── intrinsic/
        ├── intrinsic_color.txt
        ├── extrinsic_color.txt
        ├── intrinsic_depth.txt
        └── extrinsic_depth.txt

使用示例：
    python3 tools/unpack_scannet_sens.py \
        --sens /content/work_data/scene0011_00/scene0011_00.sens \
        --output-dir /content/work_data/scene0011_00 \
        --stride 15 --max-frames 200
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


COMPRESSION_COLOR_RAW = 0
COMPRESSION_COLOR_PNG = 1
COMPRESSION_COLOR_JPEG = 2

COMPRESSION_DEPTH_RAW_USHORT = 0
COMPRESSION_DEPTH_ZLIB_USHORT = 1


def _write_matrix_txt(path: Path, mat: np.ndarray) -> None:
    """将 4x4 浮点矩阵以标准空白分隔文本写入文件。"""
    np.savetxt(str(path), mat.reshape(4, 4), fmt="%.6f")


def unpack_sens_file(
    sens_path: str,
    output_dir: str,
    frame_stride: int = 15,
    max_frames: Optional[int] = None,
    skip_invalid_pose: bool = True,
    verbose: bool = True,
) -> Dict[str, object]:
    """解析 ScanNet `.sens` v4 文件并按步长导出 `color/`、`depth/`、`pose/` 与 `intrinsic/`。

    Args:
        sens_path: 输入 `.sens` 二进制文件路径。
        output_dir: 导出目录（可直接指向包含 `.ply` 的场景根目录）。
        frame_stride: 抽帧步长（每隔多少帧导出一帧，默认 15）。
        max_frames: 最多导出多少有效帧（None 表示遍历完整文件）。
        skip_invalid_pose: 是否跳过包含 NaN / Inf 的无效位姿帧。
        verbose: 是否打印进度摘要。

    Returns:
        解包统计字典（含总帧数、实际导出帧数、分辨率与内参信息）。
    """
    sens_file = Path(sens_path)
    if not sens_file.is_file():
        raise FileNotFoundError(f"未找到 .sens 文件: {sens_path}")

    stride = max(1, int(frame_stride))
    out_root = Path(output_dir)
    color_dir = out_root / "color"
    depth_dir = out_root / "depth"
    pose_dir = out_root / "pose"
    intr_dir = out_root / "intrinsic"
    for d in (color_dir, depth_dir, pose_dir, intr_dir):
        d.mkdir(parents=True, exist_ok=True)

    exported = 0
    invalid_poses = 0

    with open(sens_file, "rb") as f:
        # 1) 解析文件头（ScanNet .sens v4 规范）
        version = struct.unpack("<I", f.read(4))[0]
        if version != 4:
            raise ValueError(f"仅支持 ScanNet .sens v4 格式，当前文件版本: {version}")

        strlen = struct.unpack("<Q", f.read(8))[0]
        sensor_name = f.read(strlen).decode("utf-8", errors="replace")

        intrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        extrinsic_color = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        intrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
        extrinsic_depth = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()

        color_comp, depth_comp = struct.unpack("<ii", f.read(8))
        color_w, color_h, depth_w, depth_h = struct.unpack("<IIII", f.read(16))
        depth_shift = struct.unpack("<f", f.read(4))[0]
        num_frames = struct.unpack("<Q", f.read(8))[0]

        _write_matrix_txt(intr_dir / "intrinsic_color.txt", intrinsic_color)
        _write_matrix_txt(intr_dir / "extrinsic_color.txt", extrinsic_color)
        _write_matrix_txt(intr_dir / "intrinsic_depth.txt", intrinsic_depth)
        _write_matrix_txt(intr_dir / "extrinsic_depth.txt", extrinsic_depth)

        if verbose:
            print(
                f"[UnpackSens] {sens_file.name}: sensor='{sensor_name}', "
                f"total_frames={num_frames}, color={color_w}x{color_h}(comp={color_comp}), "
                f"depth={depth_w}x{depth_h}(comp={depth_comp}, shift={depth_shift}), stride={stride}"
            )

        # 2) 流式遍历所有帧：非目标帧直接 seek 跳过，零解码开销
        for frame_idx in range(num_frames):
            if max_frames is not None and exported >= max_frames:
                break

            pose = np.frombuffer(f.read(64), dtype=np.float32).reshape(4, 4).copy()
            _ts_color, _ts_depth, color_bytes_len, depth_bytes_len = struct.unpack(
                "<QQQQ", f.read(32)
            )

            need_export = (frame_idx % stride) == 0
            pose_ok = bool(np.all(np.isfinite(pose)))
            if need_export and skip_invalid_pose and not pose_ok:
                invalid_poses += 1
                need_export = False

            if not need_export:
                f.seek(color_bytes_len + depth_bytes_len, os.SEEK_CUR)
                continue

            color_raw = f.read(color_bytes_len)
            depth_raw = f.read(depth_bytes_len)

            # 写入 RGB 图像
            color_out = color_dir / f"{frame_idx}.jpg"
            if color_comp == COMPRESSION_COLOR_JPEG:
                color_out.write_bytes(color_raw)
            elif color_comp == COMPRESSION_COLOR_RAW:
                rgb_arr = np.frombuffer(color_raw, dtype=np.uint8).reshape(color_h, color_w, 3)
                cv2.imwrite(str(color_out), cv2.cvtColor(rgb_arr, cv2.COLOR_RGB2BGR))
            elif color_comp == COMPRESSION_COLOR_PNG:
                buf = np.frombuffer(color_raw, dtype=np.uint8)
                bgr_arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)
                if bgr_arr is not None:
                    cv2.imwrite(str(color_out), bgr_arr)
            else:
                raise ValueError(f"不支持的彩色压缩格式代码: {color_comp}")

            # 写入 16-bit 深度 PNG
            depth_out = depth_dir / f"{frame_idx}.png"
            if depth_comp == COMPRESSION_DEPTH_ZLIB_USHORT:
                decompressed = zlib.decompress(depth_raw)
                depth_u16 = np.frombuffer(decompressed, dtype=np.uint16).reshape(
                    depth_h, depth_w
                )
                cv2.imwrite(str(depth_out), depth_u16)
            elif depth_comp == COMPRESSION_DEPTH_RAW_USHORT:
                depth_u16 = np.frombuffer(depth_raw, dtype=np.uint16).reshape(
                    depth_h, depth_w
                )
                cv2.imwrite(str(depth_out), depth_u16)
            else:
                raise ValueError(f"不支持的深度压缩格式代码: {depth_comp}")

            # 写入 4x4 位姿矩阵
            _write_matrix_txt(pose_dir / f"{frame_idx}.txt", pose)
            exported += 1

    summary = {
        "sens_path": str(sens_file),
        "output_dir": str(out_root),
        "sensor_name": sensor_name,
        "total_frames": int(num_frames),
        "exported_frames": int(exported),
        "skipped_invalid_poses": int(invalid_poses),
        "color_size": [int(color_w), int(color_h)],
        "depth_size": [int(depth_w), int(depth_h)],
        "depth_shift": float(depth_shift),
    }
    if verbose:
        print(
            f"[UnpackSens] 解包完成: 导出 {exported} 帧（跳过无效位姿 {invalid_poses} 帧）-> {out_root}"
        )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="纯 Python 3 ScanNet .sens 抽帧解包工具")
    parser.add_argument("--sens", type=str, required=True, help="输入 .sens 文件路径")
    parser.add_argument("--output-dir", type=str, required=True, help="解包输出目录")
    parser.add_argument("--stride", type=int, default=15, help="抽帧步长（默认 15）")
    parser.add_argument(
        "--max-frames", type=int, default=None, help="可选：最多导出有效帧数量"
    )
    args = parser.parse_args()
    unpack_sens_file(
        sens_path=args.sens,
        output_dir=args.output_dir,
        frame_stride=args.stride,
        max_frames=args.max_frames,
    )


if __name__ == "__main__":
    main()
