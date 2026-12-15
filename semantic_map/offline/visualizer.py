"""路线 A 无头可视化导出模块（适配 Google Colab 与远程 Linux 服务器）。

提供三类无需桌面 GUI 弹窗的可视化产物：
1. `export_bev_scene_graph_png`：2D 鸟瞰图（房间区域 + 墙体 + 物体包围盒 + 空间关系箭头）；
2. `export_object_gallery_png`：物体节点 Top-1 最佳观测视角画廊拼图（附类别与房间标注）；
3. `export_interactive_3d_html`：交互式 Plotly 3D HTML（点云 + 3D AABB 线框 + 空间关系连线）。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import cv2
import matplotlib

matplotlib.use("Agg")  # 强制无头后端，避免 Colab / 远程 SSH 报错
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np

from semantic_map.offline.schema import GeometryDecompositionResult, SceneGraph


BBOX_WIREFRAME_EDGES = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def export_bev_scene_graph_png(
    geom: Optional[GeometryDecompositionResult],
    scene_graph: SceneGraph,
    output_path: str,
) -> str:
    """导出 2D 俯视鸟瞰场景图 PNG（含地面/墙体、房间框、物体框与空间关系连线）。"""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 8), dpi=150)

    # 1) 绘制下采样后的地面与墙体散点作为底图
    if geom is not None and geom.points.shape[0] > 0:
        ground_pts = geom.points[geom.ground_mask]
        if ground_pts.shape[0] > 0:
            step = max(1, ground_pts.shape[0] // 8000)
            ax.scatter(
                ground_pts[::step, 0],
                ground_pts[::step, 1],
                c="#e6e6e6",
                s=2,
                alpha=0.5,
                label="floor",
            )
        wall_pts = geom.points[geom.wall_mask]
        if wall_pts.shape[0] > 0:
            step = max(1, wall_pts.shape[0] // 8000)
            ax.scatter(
                wall_pts[::step, 0],
                wall_pts[::step, 1],
                c="#444444",
                s=3,
                alpha=0.7,
                label="walls",
            )

    # 2) 绘制房间区域包络与标签
    room_cmap = plt.get_cmap("Pastel1")
    for idx, room in enumerate(scene_graph.rooms):
        rx0, ry0 = room.bbox_min[0], room.bbox_min[1]
        rw = room.bbox_max[0] - rx0
        rh = room.bbox_max[1] - ry0
        color = room_cmap(idx % 9)
        ax.add_patch(
            Rectangle(
                (rx0, ry0),
                rw,
                rh,
                linewidth=1.5,
                linestyle="--",
                edgecolor="#2b6cb0",
                facecolor=color,
                alpha=0.22,
            )
        )
        ax.text(
            rx0 + 0.08,
            ry0 + rh - 0.12,
            f"Room#{room.room_id}: {room.room_type} ({room.area_m2:.1f}m²)",
            fontsize=8,
            fontweight="bold",
            color="#1a365d",
            va="top",
        )

    # 3) 绘制物体节点 2D 包围盒与中心标识
    obj_cmap = plt.get_cmap("tab20")
    for idx, obj in enumerate(scene_graph.objects):
        x0, y0 = obj.bbox_min[0], obj.bbox_min[1]
        w = max(0.05, obj.bbox_max[0] - x0)
        h = max(0.05, obj.bbox_max[1] - y0)
        c = obj_cmap(idx % 20)
        ax.add_patch(
            Rectangle(
                (x0, y0), w, h, linewidth=2.0, edgecolor=c, facecolor=c, alpha=0.35
            )
        )
        ax.text(
            obj.centroid[0],
            obj.centroid[1],
            f"#{obj.node_id} {obj.category}",
            fontsize=8,
            ha="center",
            va="center",
            bbox=dict(boxstyle="round,pad=0.18", fc="white", ec=c, alpha=0.85),
        )

    # 4) 绘制物体间空间关系连线（去重双向 next_to 避免线条重叠）
    drawn_undirected = set()
    for edge in scene_graph.edges:
        if edge.object_id < 0:
            continue
        sub = scene_graph.get_object(edge.subject_id)
        obj = scene_graph.get_object(edge.object_id)
        if sub is None or obj is None:
            continue
        if edge.predicate == "next_to":
            pair = tuple(sorted((sub.node_id, obj.node_id)))
            if pair in drawn_undirected:
                continue
            drawn_undirected.add(pair)

        line_color = "#e53e3e" if edge.predicate == "on_top_of" else "#3182ce"
        ax.annotate(
            "",
            xy=(obj.centroid[0], obj.centroid[1]),
            xytext=(sub.centroid[0], sub.centroid[1]),
            arrowprops=dict(arrowstyle="->", color=line_color, lw=1.3, alpha=0.85),
        )
        mx = 0.5 * (sub.centroid[0] + obj.centroid[0])
        my = 0.5 * (sub.centroid[1] + obj.centroid[1])
        ax.text(mx, my, edge.predicate, fontsize=7, color=line_color, ha="center")

    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("World X (m)")
    ax.set_ylabel("World Y (m)")
    ax.set_title(
        f"Track A 3D Scene Graph BEV — {scene_graph.scene_id} "
        f"(Rooms={len(scene_graph.rooms)}, Objects={len(scene_graph.objects)}, Edges={len(scene_graph.edges)})"
    )
    ax.grid(True, linestyle=":", alpha=0.4)
    plt.tight_layout()
    plt.savefig(str(out), bbox_inches="tight")
    plt.close(fig)
    return str(out)


def export_object_gallery_png(
    scene_graph: SceneGraph, output_path: str, max_objects: int = 12
) -> Optional[str]:
    """将各物体节点的 Top-1 代表上下文视图拼成网格画廊图（便于 Colab 一键检查）。"""
    items = []
    for obj in scene_graph.objects:
        if len(items) >= max_objects:
            break
        img_path = None
        for view in obj.top_views:
            cand = view.context_path or view.crop_path
            if cand and Path(cand).is_file():
                img_path = cand
                break
        if img_path is not None:
            bgr = cv2.imread(img_path)
            if bgr is not None:
                items.append((obj, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)))

    if not items:
        return None

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = min(4, len(items))
    rows = int(np.ceil(len(items) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.0 * cols, 3.6 * rows), dpi=130)
    axes_arr = np.atleast_1d(axes).ravel()

    for ax, (obj, rgb) in zip(axes_arr, items):
        ax.imshow(rgb)
        ax.set_title(
            f"#{obj.node_id} {obj.category} (R{obj.room_id}, {obj.color_desc})",
            fontsize=9,
        )
        ax.axis("off")
    for ax in axes_arr[len(items) :]:
        ax.axis("off")

    fig.suptitle(f"Top-1 Representative Object Views — {scene_graph.scene_id}", fontsize=12)
    plt.tight_layout()
    plt.savefig(str(out), bbox_inches="tight")
    plt.close(fig)
    return str(out)


def export_interactive_3d_html(
    geom: Optional[GeometryDecompositionResult],
    scene_graph: SceneGraph,
    output_path: str,
    max_points: int = 18000,
) -> Optional[str]:
    """使用 Plotly 导出交互式 3D 场景图 HTML（未安装 plotly 时返回 None）。"""
    try:
        import plotly.graph_objects as go
    except ImportError:
        return None

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    traces = []

    # 1) 点云散点层
    if geom is not None and geom.points.shape[0] > 0:
        n = geom.points.shape[0]
        step = max(1, n // max_points)
        pts = geom.points[::step]
        if geom.colors is not None:
            cols = (np.clip(geom.colors[::step], 0.0, 1.0) * 255).astype(int)
            color_strs = [f"rgb({r},{g},{b})" for r, g, b in cols]
        else:
            color_strs = pts[:, 2]
        traces.append(
            go.Scatter3d(
                x=pts[:, 0],
                y=pts[:, 1],
                z=pts[:, 2],
                mode="markers",
                marker=dict(size=1.8, color=color_strs, opacity=0.65),
                name="Global PointCloud",
            )
        )

    # 2) 物体节点 3D 包围盒线框与悬停卡片
    for obj in scene_graph.objects:
        x0, y0, z0 = obj.bbox_min
        x1, y1, z1 = obj.bbox_max
        corners = [
            (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
            (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
        ]
        xs, ys, zs = [], [], []
        for i, j in BBOX_WIREFRAME_EDGES:
            xs.extend([corners[i][0], corners[j][0], None])
            ys.extend([corners[i][1], corners[j][1], None])
            zs.extend([corners[i][2], corners[j][2], None])
        traces.append(
            go.Scatter3d(
                x=xs,
                y=ys,
                z=zs,
                mode="lines",
                line=dict(width=3, color="#e53e3e"),
                name=f"#{obj.node_id} {obj.category}",
                showlegend=False,
            )
        )
        traces.append(
            go.Scatter3d(
                x=[obj.centroid[0]],
                y=[obj.centroid[1]],
                z=[obj.bbox_max[2] + 0.08],
                mode="markers+text",
                marker=dict(size=5, color="#dd6b20"),
                text=[f"#{obj.node_id} {obj.category}"],
                hovertext=[
                    f"ID: #{obj.node_id} ({obj.category})<br>"
                    f"Room: {obj.room_id}<br>Caption: {obj.caption}"
                ],
                hoverinfo="text",
                name=f"#{obj.node_id} {obj.category}",
            )
        )

    # 3) 空间关系边 3D 连线
    ex, ey, ez = [], [], []
    for edge in scene_graph.edges:
        if edge.object_id < 0:
            continue
        sub = scene_graph.get_object(edge.subject_id)
        obj = scene_graph.get_object(edge.object_id)
        if sub is None or obj is None:
            continue
        ex.extend([sub.centroid[0], obj.centroid[0], None])
        ey.extend([sub.centroid[1], obj.centroid[1], None])
        ez.extend([sub.centroid[2], obj.centroid[2], None])
    if ex:
        traces.append(
            go.Scatter3d(
                x=ex,
                y=ey,
                z=ez,
                mode="lines",
                line=dict(width=4, color="#3182ce"),
                name="Spatial Edges",
            )
        )

    fig = go.Figure(data=traces)
    fig.update_layout(
        title=f"Track A Interactive 3D Scene Graph — {scene_graph.scene_id}",
        scene=dict(aspectmode="data"),
        margin=dict(l=0, r=0, b=0, t=40),
    )
    fig.write_html(str(out))
    return str(out)
