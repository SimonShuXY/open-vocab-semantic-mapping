"""2D 语义栅格检索、LLM 指令清洗查询及 ROS2 Nav 位置检索单元测试。"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from semantic_map.query.semantic_search import (
    compress_pointcloud_to_grid,
    index_detected_classes,
    query_largest_cluster_centroid,
    query_object_locations_via_llm,
    sanitize_llm_target,
)

# 将 ROS2 功能包加入路径以便直接测试纯 Python 检索核心类 Nav
ROS_PKG_ROOT = (
    Path(__file__).resolve().parent.parent / "ros2_ws" / "src" / "semantic_nav_py"
)
if str(ROS_PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(ROS_PKG_ROOT))

from semantic_nav_py.find_location import Nav, SearchStatus


class FakeLLM:
    """用于离线单测的模拟 LLM 客户端。"""

    def __init__(self, reply: str) -> None:
        self.reply = reply

    def __call__(self, prompt: str) -> str:
        return self.reply


class TestSemanticSearchAndNav(unittest.TestCase):
    """验证 2D 栅格压缩定位、LLM 返回值清洗及 ROS2 Nav 检索协议。"""

    def test_grid_compression_and_largest_centroid(self) -> None:
        # 构造两块 chair(4) 簇：簇 A（6 个点靠近 (1, 1)），簇 B（1 个点在 (5, 5)）
        pts = np.array(
            [
                [1.0, 1.0, 0.5],
                [1.05, 1.0, 0.5],
                [1.1, 1.0, 0.5],
                [1.0, 1.05, 0.5],
                [1.05, 1.05, 0.5],
                [1.1, 1.05, 0.5],
                [5.0, 5.0, 0.5],
            ],
            dtype=np.float32,
        )
        sem = np.array([4, 4, 4, 4, 4, 4, 4], dtype=np.uint8)
        name2val = {"background": 0, "chair": 4, "desk": 3}

        grid, origin, res = compress_pointcloud_to_grid(
            pts, sem, resolution=0.1, padding=0.5
        )
        world_xy, grid_xy = query_largest_cluster_centroid(
            grid, "chair", name2val, origin, res
        )
        self.assertIsNotNone(world_xy)
        self.assertIsNotNone(grid_xy)
        # 最大连通域质心应落在 (1.05, 1.05) 附近而非孤立点 (5, 5)
        self.assertAlmostEqual(world_xy[0], 1.05, delta=0.15)
        self.assertAlmostEqual(world_xy[1], 1.05, delta=0.15)

        # 不存在的类别应返回 (None, None)
        self.assertEqual(
            query_largest_cluster_centroid(grid, "desk", name2val, origin, res),
            (None, None),
        )

    def test_llm_query_sanitization_and_empty_group_safety(self) -> None:
        self.assertEqual(sanitize_llm_target("  'red fire box'\nextra line"), "red fire box")

        sample_json = [
            [],  # 空类别组不应触发 IndexError
            [
                {
                    "ID": "red fire box-0",
                    "class": "red fire box",
                    "location(xyz)": [1.0, 2.0, 0.8],
                    "bbox2D": [[0.8, 1.8], [1.2, 2.2]],
                }
            ],
            [
                {
                    # 兼容旧版无 class 字段且类名自带连字符的情况
                    "ID": "trash-can-0",
                    "location(xyz)": [3.0, 4.0, 0.5],
                    "bbox2D": [[2.8, 3.8], [3.2, 4.2]],
                }
            ],
        ]
        classes, mapping = index_detected_classes(sample_json)
        self.assertEqual(classes, ["red fire box", "trash-can"])
        self.assertEqual(mapping["trash-can"], 2)

        with tempfile.TemporaryDirectory() as tmpdir:
            j_path = Path(tmpdir) / "objectInfo.json"
            j_path.write_text(json.dumps(sample_json), encoding="utf-8")

            # 带单引号和大写的 LLM 回复应能稳健匹配
            cls_name, locs = query_object_locations_via_llm(
                "go to the fire box", str(j_path), FakeLLM("'Red Fire Box'")
            )
            self.assertEqual(cls_name, "red fire box")
            self.assertEqual(locs, [[1.0, 2.0, 0.8]])

            # 验证 ROS2 Nav.find 各类状态码
            nav = Nav(json_path=str(j_path), target="trash-can")
            targets, status = nav.find()
            self.assertEqual(status, int(SearchStatus.SUCCESS))
            self.assertEqual(targets[0]["id"], "trash-can-0")

            nav.set_target("nonexistent")
            targets_miss, status_miss = nav.find()
            self.assertEqual(targets_miss, [])
            self.assertEqual(status_miss, int(SearchStatus.NOT_FOUND))

            nav.set_path(str(Path(tmpdir) / "missing.json"))
            _, status_err = nav.find()
            self.assertEqual(status_err, int(SearchStatus.ERROR))


if __name__ == "__main__":
    unittest.main()
