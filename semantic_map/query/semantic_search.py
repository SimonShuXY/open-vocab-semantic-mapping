"""2D 语义栅格地图检索与 LLM 自然语言目标查询模块。

整理自原始 `util/search.py`，完整保留两套语义查询能力：
1. **2D 语义栅格检索**：将 3D 语义点云垂直投影到 XY 平面栅格（按多数投票），
   使用 4-邻域连通域标记提取目标类别的最大连通区域质心（世界坐标 + 栅格坐标）并可视化；
2. **LLM 自然语言检索**：结合 `objectInfo.json` 中已建图检测到的目标类别列表，
   调用本地 Ollama（或其他 OpenAI 兼容服务）解析自然语言导航指令并返回目标三维坐标。

重点修复的原始 Bug：
- 修复 `target.replace("'", "")` 未赋值返回值以及未去除换行符导致 `KeyError` 的问题；
- 修复 `objectInfo.json` 中某类别为空列表时 `obj_group[0]['ID']` 触发 `IndexError` 的问题；
- 优先读取显式 `"class"` 字段，兼容旧版 JSON 时改用 `rsplit("-", 1)` 防止带连字符类别名截断；
- 修复 `visualize_grid_with_centroid` 在未检测到目标（`centroid_grid is None`）时的解包崩溃。
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label as cc_label

from semantic_map.config import ProjectConfig, load_config
from semantic_map.mapping.map_builder import load_semantic_ply
from semantic_map.query.llm_client import LLMClient, VLMClient


def compress_pointcloud_to_grid(
    points: np.ndarray,
    semantics: np.ndarray,
    resolution: float = 0.05,
    padding: float = 1.0,
) -> Tuple[np.ndarray, Tuple[float, float], float]:
    """将 (N, 3) 语义点云垂直压缩至 2D XY 语义栅格地图（每个栅格取票数最多的类别）。

    Args:
        points: 点云坐标数组，形状 (N, 3)。
        semantics: 每点语义标签数组，形状 (N,)。
        resolution: 栅格分辨率（米/格）。
        padding: 地图边界外扩留白（米）。

    Returns:
        (grid, origin, resolution):
        - `grid`: (H, W) int32 语义栅格矩阵
        - `origin`: `(x_min, y_min)` 栅格 `(0, 0)` 对应的世界坐标原点
        - `resolution`: 实际使用的栅格分辨率（米/格）
    """
    xs = points[:, 0]
    ys = points[:, 1]
    x_min, x_max = float(xs.min()) - padding, float(xs.max()) + padding
    y_min, y_max = float(ys.min()) - padding, float(ys.max()) + padding

    width = int(np.ceil((x_max - x_min) / resolution))
    height = int(np.ceil((y_max - y_min) / resolution))
    grid = np.zeros((height, width), dtype=np.int32)

    # 计算每个 3D 点落入的 2D 栅格索引
    ix = np.floor((xs - x_min) / resolution).astype(int)
    iy = np.floor((ys - y_min) / resolution).astype(int)
    valid = (ix >= 0) & (ix < width) & (iy >= 0) & (iy < height)
    ix, iy, sem = ix[valid], iy[valid], semantics[valid]

    # 统计每个栅格内各类别的点数并按多数投票赋值
    votes: Dict[Tuple[int, int], Counter] = defaultdict(Counter)
    for xg, yg, val in zip(ix, iy, sem):
        votes[(int(yg), int(xg))][int(val)] += 1

    for (yg, xg), ctr in votes.items():
        grid[yg, xg] = ctr.most_common(1)[0][0]

    return grid, (x_min, y_min), resolution


def query_largest_cluster_centroid(
    grid: np.ndarray,
    target_name: str,
    name_to_value: Dict[str, int],
    origin: Tuple[float, float],
    resolution: float,
) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]]]:
    """在 2D 语义栅格中查找指定类别的最大 4-邻域连通区域质心。

    Returns:
        (world_xy, grid_xy): 分别为世界坐标系 `(wx, wy)` 与栅格坐标系 `(cx, cy)`；
        若地图中不存在该类别，则返回 `(None, None)`。
    """
    if target_name not in name_to_value:
        raise KeyError(f"类别 '{target_name}' 未在类别字典中定义")

    tgt = name_to_value[target_name]
    mask = grid == tgt
    structure = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], dtype=bool)
    labeled, n_comp = cc_label(mask, structure=structure)
    if n_comp == 0:
        return None, None

    # bincount[0] 为背景像素计数，切片 [1:] 对应连通域 1..n_comp
    counts = np.bincount(labeled.ravel())[1:]
    largest_id = int(counts.argmax()) + 1
    ys, xs = np.nonzero(labeled == largest_id)
    cy, cx = float(ys.mean()), float(xs.mean())

    x0, y0 = origin
    world_x = x0 + (cx + 0.5) * resolution
    world_y = y0 + (cy + 0.5) * resolution
    return (world_x, world_y), (cx, cy)


def visualize_grid_with_centroid(
    grid: np.ndarray,
    centroid_grid: Optional[Tuple[float, float]],
    target_name: str,
    name_to_value: Dict[str, int],
) -> None:
    """绘制 2D 离散语义栅格地图并在目标质心位置叠加红色十字标注。"""
    n_cls = max(name_to_value.values()) + 1
    cmap = plt.get_cmap("tab20", n_cls)

    plt.figure(figsize=(8, 8))
    im = plt.imshow(grid, origin="lower", cmap=cmap, vmin=0, vmax=n_cls - 1)
    sorted_items = sorted(name_to_value.items(), key=lambda kv: kv[1])
    names, vals = zip(*sorted_items)
    cbar = plt.colorbar(im, ticks=list(vals))
    cbar.ax.set_yticklabels(list(names))

    if centroid_grid is not None and centroid_grid[0] is not None:
        cx, cy = centroid_grid
        plt.scatter(cx, cy, c="red", marker="x", s=100, label=f"{target_name} center")
        plt.legend(loc="upper right")

    plt.title("2D Semantic Grid Map")
    plt.xlabel("Grid X")
    plt.ylabel("Grid Y")
    plt.tight_layout()
    plt.show()


def index_detected_classes(
    objects_info: List[List[Dict[str, object]]],
) -> Tuple[List[str], Dict[str, int]]:
    """从 `objectInfo.json` 的嵌套实例列表中构建已检测类别列表及下标索引表。"""
    all_detected_classes: List[str] = []
    name_to_idx: Dict[str, int] = {}

    for idx, group in enumerate(objects_info):
        if not group:
            continue
        first_item = group[0]
        # 优先使用新版显式 class 字段，兼容旧版 "class_name-0" 格式的 ID
        if "class" in first_item and first_item["class"]:
            cls_name = str(first_item["class"])
        else:
            cls_name = str(first_item["ID"]).rsplit("-", 1)[0]
        all_detected_classes.append(cls_name)
        name_to_idx[cls_name] = idx

    return all_detected_classes, name_to_idx


def sanitize_llm_target(raw_output: str) -> str:
    """清洗大模型输出的多余空白、引号与句尾标点，便于精确查表。"""
    cleaned = raw_output.strip()
    if "\n" in cleaned:
        cleaned = cleaned.splitlines()[0].strip()
    return cleaned.strip(" '\"\t\r\n.,;:")


def search_and_show_in_gridmap(
    target_name: str,
    ply_path: str,
    name_to_value: Dict[str, int],
    resolution: float = 0.1,
    padding: float = 1.0,
    show_plot: bool = True,
) -> Optional[Tuple[float, float]]:
    """读取语义 PLY、压缩为 2D 栅格并定位目标类别的最大连通域质心。"""
    points, semantics = load_semantic_ply(ply_path)
    grid, origin, res = compress_pointcloud_to_grid(
        points, semantics, resolution=resolution, padding=padding
    )
    world_xy, grid_xy = query_largest_cluster_centroid(
        grid, target_name, name_to_value, origin, res
    )
    if world_xy is None or grid_xy is None:
        print(f"[SemanticSearch] 栅格地图中未检测到类别: {target_name}")
    else:
        print(
            f"[SemanticSearch] '{target_name}' 最大簇质心："
            f"世界坐标=({world_xy[0]:.2f}, {world_xy[1]:.2f}), "
            f"栅格坐标=({grid_xy[0]:.1f}, {grid_xy[1]:.1f})"
        )

    if show_plot:
        visualize_grid_with_centroid(grid, grid_xy, target_name, name_to_value)
    return world_xy


def query_object_locations_via_llm(
    instruction: str,
    object_info_path: str,
    llm_client: LLMClient,
) -> Tuple[Optional[str], List[List[float]]]:
    """使用 LLM 解析自然语言导航指令，并从 `objectInfo.json` 检索匹配实例的三维坐标。"""
    objects_info = json.loads(Path(object_info_path).read_text(encoding="utf-8"))
    all_classes, name_to_idx = index_detected_classes(objects_info)
    if not all_classes:
        print("[SemanticSearch] objectInfo.json 中没有任何可用实例。")
        return None, []

    prompt = (
        "You are an intelligent assistant. Given an instruction and a list of objects, "
        "please find the target object to navigate to from the list, and ONLY output its "
        "exact name from the list with no additional text. If the instruction does not "
        "match any object in the list, output none.\n"
        f"- List: {all_classes}\n"
        f'- Sentence: "{instruction}"\n'
    )
    raw_target = llm_client(prompt)
    target = sanitize_llm_target(raw_target)

    # 兼容大小写差异匹配
    lower_lookup = {cls.lower(): cls for cls in name_to_idx}
    matched_cls = lower_lookup.get(target.lower())
    if matched_cls is None:
        print(f"[SemanticSearch] 未匹配到已建图目标（LLM 输出: '{raw_target}'，候选: {all_classes}）")
        return None, []

    locations = [
        item["location(xyz)"]
        for item in objects_info[name_to_idx[matched_cls]]
        if "location(xyz)" in item
    ]
    return matched_cls, locations


def main() -> None:
    parser = argparse.ArgumentParser(description="语义地图检索工具（支持 LLM 自然语言或 2D 栅格）")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/robot_d1.yaml",
        help="配置文件路径",
    )
    parser.add_argument(
        "--mode",
        type=str,
        choices=["llm", "grid"],
        default="llm",
        help="检索模式：'llm' 基于 objectInfo.json 与大模型；'grid' 基于 semanticply.ply 2D 栅格",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="自然语言指令（llm 模式）或精确类别名（grid 模式）；留空则交互式输入",
    )
    parser.add_argument("--no-vis", action="store_true", help="grid 模式下不弹窗显示")
    args = parser.parse_args()

    cfg: ProjectConfig = load_config(args.config)
    user_query = args.query or input("请输入导航指令或目标类别名称: ").strip()

    if args.mode == "grid":
        search_and_show_in_gridmap(
            target_name=user_query,
            ply_path=cfg.query.semantic_ply_path,
            name_to_value=cfg.semantics.name_to_value,
            resolution=cfg.query.grid_resolution,
            padding=cfg.query.grid_padding,
            show_plot=not args.no_vis,
        )
    else:
        llm = LLMClient(
            base_url=cfg.query.llm_base_url,
            api_key=cfg.query.llm_api_key,
            llm_model=cfg.query.llm_model,
        )
        matched_cls, locations = query_object_locations_via_llm(
            instruction=user_query,
            object_info_path=cfg.query.object_info_path,
            llm_client=llm,
        )
        if matched_cls is not None:
            print(f"[SemanticSearch] 匹配目标类别: {matched_cls}")
            print(f"[SemanticSearch] 实例三维坐标列表: {locations}")


if __name__ == "__main__":
    main()
