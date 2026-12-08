"""语义目标位置检索器（供 ROS2 `address_resolver` 节点调用）。

整理自原始 `find_location.py`，保留原有状态码协议与 `Nav` 类接口，修复以下问题：
- 使用具名常量 `SearchStatus` 明确各状态码含义，方便上下游节点排障；
- 兼容新版显式 `"class"` 字段与旧版 `"类别名-编号"` 的 `ID` 字段（使用 `rsplit("-", 1)`
  避免含连字符的类别名被截断）；
- 增加文件存在性检查，防止配置文件路径失效时难以定位错误。
"""

from __future__ import annotations

import json
from enum import IntEnum
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class SearchStatus(IntEnum):
    """语义检索状态码（兼容原始协议编码）。"""

    ERROR = 0              # 执行异常或文件不存在
    SUCCESS = 1            # 成功检索到至少一个目标实例
    EMPTY_MAP = 2          # objectInfo.json 为空列表
    NO_VALID_INSTANCE = 3  # 存在类别项但均未包含有效实例
    NOT_FOUND = 4          # 语义地图中存在有效实例，但未匹配到请求的目标类别


class TargetNotFoundError(Exception):
    """目标类别未在语义地图中找到时抛出的自定义异常。"""

    def __init__(
        self, message: str, available_targets: Optional[List[str]] = None
    ) -> None:
        super().__init__(message)
        self.available_targets: List[str] = available_targets or []


class Nav:
    """基于 `objectInfo.json` 的语义目标实例坐标检索器。"""

    def __init__(self, json_path: str = "", target: str = "") -> None:
        self.json_path: str = json_path
        self.target: str = target

    def set_target(self, target: str) -> None:
        """设置当前待查询的目标语义类别名（自动去除首尾空白）。"""
        self.target = target.strip()

    def set_path(self, json_path: str) -> None:
        """设置语义地图实例索引文件 `objectInfo.json` 的路径。"""
        self.json_path = json_path

    def find(self) -> Tuple[List[Dict[str, object]], int]:
        """在 `objectInfo.json` 中查询目标类别对应的全部实例位置信息。

        Returns:
            (all_targets_location, status):
            - `all_targets_location`: 匹配到的实例列表，每项包含 `id`, `bbox2D` 及可选 `location(xyz)`
            - `status`: `SearchStatus` 整型状态码
        """
        path = Path(self.json_path)
        if not path.is_file():
            return [], int(SearchStatus.ERROR)

        status = int(SearchStatus.EMPTY_MAP)
        objects_info = json.loads(path.read_text(encoding="utf-8"))

        name_to_idx: Dict[str, int] = {}
        for i, obj_group in enumerate(objects_info):
            status = int(SearchStatus.NO_VALID_INSTANCE)
            if obj_group:
                first_item = obj_group[0]
                if "class" in first_item and first_item["class"]:
                    cls_name = str(first_item["class"])
                else:
                    cls_name = str(first_item["ID"]).rsplit("-", 1)[0]
                name_to_idx[cls_name] = i
                status = int(SearchStatus.NOT_FOUND)

        all_targets_location: List[Dict[str, object]] = []
        if self.target not in name_to_idx:
            return all_targets_location, status

        target_idx = name_to_idx[self.target]
        for item in objects_info[target_idx]:
            entry: Dict[str, object] = {
                "id": item["ID"],
                "bbox2D": item["bbox2D"],
            }
            if "location(xyz)" in item:
                entry["location(xyz)"] = item["location(xyz)"]
            all_targets_location.append(entry)
            status = int(SearchStatus.SUCCESS)

        return all_targets_location, status


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="离线测试语义地图实例坐标检索")
    parser.add_argument(
        "--json-path",
        type=str,
        default="outputs/semantic_map/objectInfo.json",
        help="objectInfo.json 文件路径",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="red fire box",
        help="目标语义类别名称",
    )
    cli_args = parser.parse_args()

    nav = Nav(json_path=cli_args.json_path, target=cli_args.target)
    locations, code = nav.find()
    print(f"status={code}, targets={locations}")
