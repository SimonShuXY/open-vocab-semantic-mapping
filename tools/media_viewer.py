#!/usr/bin/env python3
"""相机序列帧播放与点云高度/法线可视化工具（原 `util/image_play.py`）。

支持两种调试模式：
- `--images <folder>`: 按时间戳顺序连续回放相机导出的序列图像；
- `--pcd <file.pcd/.ply>`: 加载激光点云，估计法线并按 Z 轴高度伪彩色渲染展示。
"""

from __future__ import annotations

import argparse
import os

import cv2
import matplotlib.pyplot as plt
import numpy as np


def play_image_sequence(folder: str, fps: float = 30.0) -> None:
    """按数字时间戳升序播放文件夹内的图像序列。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp"}
    imgs = sorted(
        [f for f in os.listdir(folder) if os.path.splitext(f)[1].lower() in exts],
        key=lambda fn: int(os.path.splitext(fn)[0]),
    )
    if not imgs:
        print(f"[MediaViewer] 目录中没有可播放的图像: {folder}")
        return

    delay = 1.0 / max(fps, 1e-3)
    plt.ion()
    fig, ax = plt.subplots()
    im_obj = None

    for fn in imgs:
        img_bgr = cv2.imread(os.path.join(folder, fn))
        if img_bgr is None:
            continue
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        if im_obj is None:
            im_obj = ax.imshow(img_rgb)
            ax.axis("off")
        else:
            im_obj.set_data(img_rgb)
        ax.set_title(fn)
        plt.pause(delay)

    plt.ioff()
    plt.show()


def view_pointcloud_by_height(pcd_path: str, normal_radius: float = 0.1) -> None:
    """加载点云，估计表面法线并按 Z 轴高度以 Viridis 色图渲染显示。"""
    import open3d as o3d

    pcd = o3d.io.read_point_cloud(pcd_path)
    points = np.asarray(pcd.points)
    if points.size == 0:
        raise RuntimeError(f"点云为空或读取失败: {pcd_path}")

    pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=normal_radius, max_nn=30
        )
    )
    axes = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.3)

    z_values = points[:, 2]
    z_span = float(np.max(z_values) - np.min(z_values))
    normalized_z = (z_values - np.min(z_values)) / (z_span if z_span > 1e-6 else 1.0)
    colors = plt.cm.viridis(normalized_z)[:, :3]
    pcd.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([pcd, axes], window_name=os.path.basename(pcd_path))


def main() -> None:
    parser = argparse.ArgumentParser(description="相机序列帧播放与点云高度可视化工具")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--images", type=str, help="按时间戳命名图像所在目录")
    group.add_argument("--pcd", type=str, help="待可视化的 .pcd / .ply 点云文件路径")
    parser.add_argument("--fps", type=float, default=30.0, help="图像序列回放帧率")
    args = parser.parse_args()

    if args.images:
        play_image_sequence(args.images, fps=args.fps)
    else:
        view_pointcloud_by_height(args.pcd)


if __name__ == "__main__":
    main()
