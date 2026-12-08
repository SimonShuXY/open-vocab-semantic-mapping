"""3D 语义实例聚类、代表性视角筛选与 3D 包围盒回投绘制模块。

该模块整理自原始 `util/bbox3D.py`，严格保留核心算法：
- 基于 Open3D DBSCAN 对单个语义类别进行 3D 实例分割，提取 AABB 与 OBB；
- 回溯 2D 连通域质心落入 AABB 内的历史关键帧，按 `0.7 * 覆盖率 + 0.3 * 中心度`
  选出每个实例的 Top-K 最佳观测视角并归档图像、掩码与位姿；
- 使用 Cohen–Sutherland 算法裁剪绘制 3D 包围盒线框。

同时修复了原始实现中的三个关键 Bug：
1. 修复 `project_box_to_image` 遗漏 `base2lidar / lidar2cam` 外参链、硬编码针孔内参
   及忽略鱼眼畸变的问题（统一复用 `CameraRig`）；
2. 新增相机近平面 3D 裁剪（`clip_segment_near_plane`），彻底解决包围盒部分顶点位于
   相机后方（`Z <= 0`）时投影除法符号翻转导致的穿屏乱线；
3. 在输出的 `objectInfo.json` 中同时写入显式 `"class"` 字段与 `"ID"` 字段，并消除
   Top-K 循环内重复拷贝标定文件的冗余 I/O。
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from shutil import copyfile
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from semantic_map.mapping.camera_model import CameraRig, load_one_odom


# 3D 长方体 8 个顶点的 12 条棱边连接关系（底面 4 条 + 顶面 4 条 + 侧棱 4 条）
BBOX_EDGES: List[Tuple[int, int]] = [
    (0, 1), (1, 2), (2, 3), (3, 0),
    (4, 5), (5, 6), (6, 7), (7, 4),
    (0, 4), (1, 5), (2, 6), (3, 7),
]


def clean_cluster_with_sor(
    cluster_pcd, nb_neighbors: int = 200, std_ratio: float = 0.05
):
    """使用统计离群点滤波（Statistical Outlier Removal）清理实例簇边缘稀疏噪声点。"""
    return cluster_pcd.remove_statistical_outlier(
        nb_neighbors=nb_neighbors, std_ratio=std_ratio
    )


def extract_and_clean_hulls(
    points: np.ndarray,
    semantics: np.ndarray,
    target_label: int,
    eps: float = 0.3,
    min_points: int = 50,
    sor_nb: int = 30,
    sor_std: float = 1.0,
) -> List[Dict[str, object]]:
    """提取指定类别的 3D 实例，执行 SOR 离群点剔除并计算 AABB、OBB 与凸包网格。"""
    import open3d as o3d

    idxs = np.where(semantics == target_label)[0]
    if idxs.size == 0:
        return []

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[idxs]))
    labels = np.array(
        pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    )
    max_lbl = int(labels.max())

    results: List[Dict[str, object]] = []
    for lbl in range(max_lbl + 1):
        mask = labels == lbl
        if not np.any(mask):
            continue

        sub_indices = idxs[mask]
        cluster_pcd = pcd.select_by_index(np.where(mask)[0])
        cleaned_pcd, keep = clean_cluster_with_sor(
            cluster_pcd, nb_neighbors=sor_nb, std_ratio=sor_std
        )
        if len(keep) < 4:
            continue

        kept_global_idxs = sub_indices[keep]
        aabb = cleaned_pcd.get_axis_aligned_bounding_box()
        obb = cleaned_pcd.get_oriented_bounding_box()
        hull, _ = cleaned_pcd.compute_convex_hull()
        hull.paint_uniform_color([1, 0, 0])

        results.append(
            {
                "indices": kept_global_idxs,
                "aabb": aabb,
                "obb": obb,
                "hull": hull,
            }
        )
    return results


def extract_all_bboxes(
    points: np.ndarray,
    semantics: np.ndarray,
    target_label: int,
    eps: float = 0.3,
    min_points: int = 100,
) -> List[Dict[str, object]]:
    """从三维语义点云中按 DBSCAN 聚类提取目标类别的全部 3D 实例包围盒。

    Args:
        points: 全局点云坐标，形状 (N, 3)。
        semantics: 每点语义标签数组，形状 (N,)。
        target_label: 待提取实例的目标语义标签值。
        eps: DBSCAN 邻域半径（米）。
        min_points: DBSCAN 最小核心点数量。

    Returns:
        实例字典列表，每项包含 `'indices'`, `'aabb'`, `'obb'`。
    """
    import open3d as o3d

    idxs = np.where(semantics == target_label)[0]
    if idxs.size == 0:
        return []

    target_pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points[idxs]))
    labels = np.array(
        target_pcd.cluster_dbscan(eps=eps, min_points=min_points, print_progress=False)
    )

    bboxes: List[Dict[str, object]] = []
    for inst_id in np.unique(labels):
        if inst_id < 0:
            continue
        mask = labels == inst_id
        inst_idxs = idxs[mask]
        inst_pcd = target_pcd.select_by_index(np.where(mask)[0])
        bboxes.append(
            {
                "indices": inst_idxs,
                "aabb": inst_pcd.get_axis_aligned_bounding_box(),
                "obb": inst_pcd.get_oriented_bounding_box(),
            }
        )
    return bboxes


def compute_out_code(x: float, y: float, width: int, height: int) -> int:
    """计算二维像素点 (x, y) 相对于图像矩形 `[0, width] x [0, height]` 的区域编码。"""
    inside, left, right, bottom, top = 0, 1, 2, 4, 8
    code = inside
    if x < 0:
        code |= left
    elif x > width:
        code |= right
    if y < 0:
        code |= bottom
    elif y > height:
        code |= top
    return code


def cohen_sutherland_clip(
    p1: Tuple[float, float], p2: Tuple[float, float], width: int, height: int
) -> Optional[Tuple[Tuple[float, float], Tuple[float, float]]]:
    """使用 Cohen–Sutherland 算法对二维线段进行图像边界裁剪。

    Args:
        p1, p2: 线段两端点像素坐标 `(x, y)`。
        width, height: 图像宽高。

    Returns:
        裁剪后的新端点 `((x0, y0), (x1, y1))`；若整条线段在视野之外返回 None。
    """
    left, right, bottom, top = 1, 2, 4, 8
    x0, y0 = float(p1[0]), float(p1[1])
    x1, y1 = float(p2[0]), float(p2[1])
    out0 = compute_out_code(x0, y0, width, height)
    out1 = compute_out_code(x1, y1, width, height)

    while True:
        if not (out0 | out1):
            return (x0, y0), (x1, y1)
        if out0 & out1:
            return None

        out = out0 or out1
        if out & top:
            x = x0 + (x1 - x0) * (height - y0) / (y1 - y0)
            y = float(height)
        elif out & bottom:
            x = x0 + (x1 - x0) * (0.0 - y0) / (y1 - y0)
            y = 0.0
        elif out & right:
            y = y0 + (y1 - y0) * (width - x0) / (x1 - x0)
            x = float(width)
        elif out & left:
            y = y0 + (y1 - y0) * (0.0 - x0) / (x1 - x0)
            x = 0.0

        if out == out0:
            x0, y0 = x, y
            out0 = compute_out_code(x0, y0, width, height)
        else:
            x1, y1 = x, y
            out1 = compute_out_code(x1, y1, width, height)


def clip_segment_near_plane(
    p1_cam: np.ndarray, p2_cam: np.ndarray, z_near: float = 0.05
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    """在相机坐标系下用近裁剪面 `Z = z_near` 裁剪三维线段。

    防止包围盒部分顶点位于相机后方（`Z <= 0`）时，投影产生符号反转的异常连线。

    Args:
        p1_cam, p2_cam: 相机坐标系下的三维端点，形状 (3,)。
        z_near: 近平面最小深度阈值（米）。

    Returns:
        裁剪后的三维端点对 `(q1, q2)`；若两端点均在近平面后方则返回 None。
    """
    z1, z2 = float(p1_cam[2]), float(p2_cam[2])
    in1, in2 = z1 >= z_near, z2 >= z_near

    if not in1 and not in2:
        return None
    if in1 and in2:
        return p1_cam, p2_cam

    # 计算线段与平面 Z = z_near 的线性交点参数 t in [0, 1]
    t = (z_near - z1) / (z2 - z1)
    p_inter = p1_cam + t * (p2_cam - p1_cam)
    return (p1_cam, p_inter) if in1 else (p_inter, p2_cam)


def project_box_to_image(
    box_corners_world: np.ndarray,
    pose_base2world: np.ndarray,
    image: np.ndarray,
    camera_rig: CameraRig,
    side: str = "left",
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
    z_near: float = 0.05,
) -> np.ndarray:
    """将世界系 3D 包围盒 8 个顶点按与建图一致的外参与畸变模型投影并绘制到图像上。

    Args:
        box_corners_world: (8, 3) 世界坐标系包围盒顶点。
        pose_base2world: (4, 4) 当前帧里程计位姿 `T_world_base`。
        image: (H, W, 3) BGR 图像。
        camera_rig: 与建图阶段一致的 `CameraRig` 几何投影器。
        side: 相机侧别（`"left"` 或 `"right"`）。
        color: 线框 BGR 颜色。
        thickness: 线宽（像素）。
        z_near: 相机近裁剪面深度阈值（米）。

    Returns:
        绘制了 3D 包围盒线框的图像副本。
    """
    img = image.copy()
    h, w = img.shape[:2]

    # 1) 通过完整外参链将 8 个顶点变换至相机光心坐标系
    pts_cam = camera_rig.world_to_camera_points(
        box_corners_world, pose_base2world, side=side
    )

    # 2) 逐条边先做 3D 近平面裁剪，再投影至图像平面并用 Cohen-Sutherland 做 2D 边界裁剪
    for i, j in BBOX_EDGES:
        clipped_3d = clip_segment_near_plane(pts_cam[i], pts_cam[j], z_near=z_near)
        if clipped_3d is None:
            continue

        seg_cam = np.vstack([clipped_3d[0], clipped_3d[1]])
        seg_uv = camera_rig.project_camera_points(
            seg_cam, img_size=(h, w), side=side
        )
        clipped_2d = cohen_sutherland_clip(
            (float(seg_uv[0, 0]), float(seg_uv[0, 1])),
            (float(seg_uv[1, 0]), float(seg_uv[1, 1])),
            w,
            h,
        )
        if clipped_2d is None:
            continue

        (x0, y0), (x1, y1) = clipped_2d
        cv2.line(
            img,
            (int(round(x0)), int(round(y0))),
            (int(round(x1)), int(round(y1))),
            color,
            thickness,
        )

    return img


def select_representative_views(
    corners_world: np.ndarray,
    mask_paths: Sequence[str],
    image_paths: Sequence[str],
    pose_paths: Sequence[str],
    sides: Sequence[str],
    calibration_path: str,
    camera_rig: CameraRig,
    categories: Sequence[int],
    out_dir: str,
    top_k: int = 3,
) -> List[str]:
    """根据掩码面积占比与画面中心度，为指定实例筛选并归档 Top-K 最佳观测视角。

    评分公式（与原始实现一致）：
        `score = 0.7 * coverage + 0.3 * centerness`
    其中：
    - `coverage = 目标像素数 / (H * W)`
    - `centerness = 1 - hypot(xm - cx, ym - cy) / hypot(cx, cy)`

    Returns:
        已归档的代表视角原图路径列表。
    """
    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    stored_files: List[str] = []

    scores: Dict[int, List[Tuple[float, int]]] = {int(c): [] for c in categories}

    # 1) 逐候选帧计算目标类别的观测质量得分
    for idx, mask_path in enumerate(mask_paths):
        mask = cv2.imread(mask_path, cv2.IMREAD_UNCHANGED)
        if mask is None:
            continue
        h, w = mask.shape[:2]
        cx, cy = w * 0.5, h * 0.5
        max_dist = float(np.hypot(cx, cy))

        for c in categories:
            ys, xs = np.where(mask == c)
            cnt = ys.size
            if cnt == 0:
                continue

            coverage = float(cnt) / float(h * w)
            ym, xm = float(ys.mean()), float(xs.mean())
            dist = float(np.hypot(xm - cx, ym - cy))
            centerness = 1.0 - dist / max_dist if max_dist > 0 else 1.0
            score = coverage * 0.7 + centerness * 0.3
            scores[int(c)].append((score, idx))

    # 每个实例目录仅拷贝一次标定文件，避免在 Top-K 循环内重复拷贝
    if os.path.exists(calibration_path):
        calib_ext = Path(calibration_path).suffix or ".json"
        copyfile(calibration_path, str(out_root / f"calibration{calib_ext}"))

    # 2) 按得分降序保存 Top-K 视角文件并生成带 3D 线框的重投影可视化图
    for cat, ranked_list in scores.items():
        top_items = sorted(ranked_list, key=lambda x: x[0], reverse=True)[:top_k]
        for rank, (_, idx) in enumerate(top_items, start=1):
            m_src = mask_paths[idx]
            i_src = image_paths[idx]
            p_src = pose_paths[idx]
            side = sides[idx]
            base = Path(i_src).stem

            m_dir = out_root / "mask" / side
            i_dir = out_root / "img" / side
            p_dir = out_root / "pose"
            bbox_img_dir = out_root / "img_with_bbox" / side
            for d in (m_dir, i_dir, p_dir, bbox_img_dir):
                d.mkdir(parents=True, exist_ok=True)

            m_dst = str(m_dir / f"{base}.png")
            i_dst = str(i_dir / f"{base}.jpg")
            p_dst = str(p_dir / f"{base}.txt")

            copyfile(m_src, m_dst)
            copyfile(i_src, i_dst)
            copyfile(p_src, p_dst)
            stored_files.append(i_dst)
            print(f"[InstanceExtractor] 类别 {cat} Top{rank} -> frame {base} ({side})")

            pose = load_one_odom(p_dst)
            img = cv2.imread(i_dst)
            if pose is not None and img is not None:
                img_with_box = project_box_to_image(
                    box_corners_world=corners_world,
                    pose_base2world=pose,
                    image=img,
                    camera_rig=camera_rig,
                    side=side,
                )
                cv2.imwrite(str(bbox_img_dir / f"{base}.jpg"), img_with_box)

    return stored_files


def extract_instances(
    label: int,
    obj_class: str,
    bboxes: Sequence[Dict[str, object]],
    output_result_dir: str,
    mask_output_dir: str,
    pose_dir: str,
    calibration_path: str,
    camera_rig: CameraRig,
    frame2info: Dict[str, Dict[int, List[Dict[str, object]]]],
    top_k: int = 3,
) -> Tuple[List[Dict[str, object]], List[str]]:
    """导出单个类别的全部 3D 实例元数据、包围盒 JSON 与代表性多视角图像。

    Args:
        label: 语义标签整数值。
        obj_class: 语义类别名称（如 `"chair"`）。
        bboxes: 由 `extract_all_bboxes` 生成的实例包围盒列表。
        output_result_dir: 最终结果输出根目录。
        mask_output_dir: 建图阶段生成的掩码与原图缓存根目录。
        pose_dir: 里程计位姿 `.txt` 目录。
        calibration_path: 相机标定文件路径。
        camera_rig: 统一相机内外参投影器。
        frame2info: 关键帧连通域 3D 质心索引表。
        top_k: 每个实例保存的代表性视角数量。

    Returns:
        (data_list, id_list):
        - `data_list`: 可直接写入 `objectInfo.json` 的实例记录列表
        - `id_list`: 实例唯一 ID 列表（如 `["chair-0", "chair-1"]`）
    """
    data_list: List[Dict[str, object]] = []
    id_list: List[str] = []
    print(f"[InstanceExtractor] 共检测到 {len(bboxes)} 个 '{obj_class}' 实例。")

    for i, box in enumerate(bboxes):
        aabb = box["aabb"]
        obb = box["obb"]
        x_min, y_min, z_min = [float(v) for v in aabb.min_bound]
        x_max, y_max, z_max = [float(v) for v in aabb.max_bound]

        print(
            f"  实例 {i}: 点数={box['indices'].size}, "
            f"AABB=[({x_min:.2f},{y_min:.2f},{z_min:.2f}) -> ({x_max:.2f},{y_max:.2f},{z_max:.2f})], "
            f"OBB center={np.round(obb.center, 3)}"
        )

        # 构造 AABB 八个角点（用于回投可视化）
        corners = np.array(
            [
                [x_min, y_min, z_min],
                [x_max, y_min, z_min],
                [x_max, y_max, z_min],
                [x_min, y_max, z_min],
                [x_min, y_min, z_max],
                [x_max, y_min, z_max],
                [x_max, y_max, z_max],
                [x_min, y_max, z_max],
            ],
            dtype=np.float64,
        )

        instance_dir = Path(output_result_dir) / obj_class / f"box{i}"
        instance_dir.mkdir(parents=True, exist_ok=True)

        # 保存单个实例的 3D 包围盒 JSON
        bbox_info = {
            "min_bound": [x_min, y_min, z_min],
            "max_bound": [x_max, y_max, z_max],
        }
        (instance_dir / "bbox.json").write_text(
            json.dumps(bbox_info, indent=2), encoding="utf-8"
        )

        # 回溯 2D 连通域 3D 质心落在该实例 AABB 内的候选观测帧
        matched_frames: List[str] = []
        for frame_key, sem_dict in frame2info.items():
            comp_list = sem_dict.get(label, [])
            for comp in comp_list:
                cx, cy, cz = comp["avg_coord"]
                if (x_min <= cx <= x_max) and (y_min <= cy <= y_max) and (z_min <= cz <= z_max):
                    matched_frames.append(frame_key)
                    break

        if not matched_frames:
            continue

        mask_root = Path(mask_output_dir)
        pose_root = Path(pose_dir)
        select_img_paths: List[str] = []
        select_mask_paths: List[str] = []
        select_pose_paths: List[str] = []
        select_sides: List[str] = []

        for frame_key in matched_frames:
            frame_id, side = frame_key.rsplit("_", 1)
            img_path = mask_root / side / "raw_img" / f"{frame_id}.jpg"
            mask_path = mask_root / side / "mask" / f"{frame_id}.png"
            pose_path = pose_root / f"{frame_id}.txt"
            if img_path.exists() and mask_path.exists() and pose_path.exists():
                select_img_paths.append(str(img_path))
                select_mask_paths.append(str(mask_path))
                select_pose_paths.append(str(pose_path))
                select_sides.append(side)

        if not select_img_paths:
            continue

        stored_files = select_representative_views(
            corners_world=corners,
            mask_paths=select_mask_paths,
            image_paths=select_img_paths,
            pose_paths=select_pose_paths,
            sides=select_sides,
            calibration_path=calibration_path,
            camera_rig=camera_rig,
            categories=[label],
            out_dir=str(instance_dir),
            top_k=top_k,
        )

        inst_id = f"{obj_class}-{i}"
        data_list.append(
            {
                "ID": inst_id,
                "class": obj_class,
                "location(xyz)": [
                    (x_max + x_min) * 0.5,
                    (y_max + y_min) * 0.5,
                    (z_max + z_min) * 0.5,
                ],
                "bbox2D": [[x_min, y_min], [x_max, y_max]],
                "bbox3D": {
                    "min_bound": [x_min, y_min, z_min],
                    "max_bound": [x_max, y_max, z_max],
                },
                "image instance store path": stored_files,
            }
        )
        id_list.append(inst_id)

    return data_list, id_list
