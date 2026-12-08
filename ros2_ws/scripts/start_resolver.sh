#!/usr/bin/env bash
# 启动语义地址解析节点（可通过 --ros-args -p json_path:=... 指定 objectInfo.json）
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../install/setup.bash"
ros2 run semantic_nav_py address_resolver "$@"
