"""ROS2 语义目标类别定时发布节点（用于联调测试）。

向 `/goal_class` 话题周期性发布目标语义类别字符串，目标名称与发送周期均支持
通过 ROS2 参数动态覆写。
"""

from __future__ import annotations

import rclpy
from rclpy.node import Node
from std_msgs.msg import String


class ClassPublisher(Node):
    """周期性发布目标语义类别名称的测试发布者节点。"""

    def __init__(self, node_name: str = "goal_class_publisher") -> None:
        super().__init__(node_name)
        self.declare_parameter("class_topic", "goal_class")
        self.declare_parameter("goal_class", "red fire box")
        self.declare_parameter("publish_period", 2.0)

        topic_name = str(self.get_parameter("class_topic").value)
        period = float(self.get_parameter("publish_period").value)

        self.command_publisher = self.create_publisher(String, topic_name, 10)
        self.timer = self.create_timer(period, self.timer_callback)
        self.get_logger().info(
            f"目标类别发布节点已启动: {node_name} -> 话题={topic_name}, 周期={period}s"
        )

    def timer_callback(self) -> None:
        """定时器回调：读取当前参数中的目标类别并发布。"""
        msg = String()
        msg.data = str(self.get_parameter("goal_class").value)
        self.command_publisher.publish(msg)
        self.get_logger().info(f"已发布目标语义类别指令: {msg.data}")


def main(args=None) -> None:
    rclpy.init(args=args)
    node = ClassPublisher("goal_class_publisher")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
