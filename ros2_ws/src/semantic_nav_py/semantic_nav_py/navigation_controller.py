"""ROS2 下游导航控制接收节点（框架接口）。

订阅 `/target_locations` 话题，解析由 `address_resolver` 发布的目标实例 JSON 列表。
当前作为底盘控制 / Nav2 导航接口的对接桩模块，后续可在 `dispatch_navigation_goal`
中接入 Nav2 `NavigateToPose` Action 或机器人底盘速度控制器。
"""

from __future__ import annotations

import json
from typing import Dict, List

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class NavigationController(Node):
    """接收目标坐标列表并触发下游路径规划/底盘控制的节点。"""

    def __init__(self, node_name: str = "navigation_controller") -> None:
        super().__init__(node_name)
        self.declare_parameter("locations_topic", "target_locations")
        topic_name = str(self.get_parameter("locations_topic").value)

        self.command_sub = self.create_subscription(
            String, topic_name, self.command_callback, 10
        )
        self.get_logger().info(
            f"导航控制接收节点已启动: {node_name}，监听话题: {topic_name}"
        )

    def dispatch_navigation_goal(self, targets: List[Dict[str, object]]) -> None:
        """向下游路径规划器（如 Nav2）下发导航目标的预留扩展点。"""
        first_target = targets[0]
        target_id = first_target.get("id", "unknown")
        bbox2d = first_target.get("bbox2D")
        location = first_target.get("location(xyz)")
        self.get_logger().info(
            f"[NavHook] 选取首个目标实例 {target_id}: "
            f"location={location}, bbox2D={bbox2d}（此处接入 Nav2/底盘控制接口）"
        )

    def command_callback(self, msg: String) -> None:
        """解析目标位置 JSON 消息；若为纯文本测试指令亦做兼容日志输出。"""
        try:
            payload = json.loads(msg.data)
        except json.JSONDecodeError:
            self.get_logger().warn(f"收到非 JSON 原始控制消息: [{msg.data}]")
            return

        status = payload.get("status", 0)
        targets = payload.get("targets", [])
        if status == 1 and targets:
            self.get_logger().info(f"收到有效导航目标，共 {len(targets)} 个候选实例。")
            self.dispatch_navigation_goal(targets)
        else:
            self.get_logger().warn(
                f"未获取到有效目标（status={status}, query={payload.get('query_class')}）。"
            )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = NavigationController("navigation_controller")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
