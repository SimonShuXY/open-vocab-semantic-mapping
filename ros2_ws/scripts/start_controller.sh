#!/usr/bin/env bash
# 启动下游导航控制接收节点
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../install/setup.bash"
ros2 run semantic_nav_py navigation_controller "$@"
