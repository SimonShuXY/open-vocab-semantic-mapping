#!/usr/bin/env bash
# 启动目标语义类别发布节点
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/../install/setup.bash"
ros2 run semantic_nav_py goal_class_publisher "$@"
