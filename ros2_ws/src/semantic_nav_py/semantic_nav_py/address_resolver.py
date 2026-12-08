"""ROS2 语义地址解析节点（订阅目标类别名，发布语义地图中的实例坐标 JSON）。

修复了原始代码中在 ROS2 `Node.__init__` 内直接调用 `argparse.parse_args()` 导致
使用 `ros2 launch` 或传入 `--ros-args -p ...` 时报错退出的 Bug，统一改用 ROS2
标准参数系统声明 `json_path`、`class_topic` 与 `locations_topic`。
"""

from __future__ import annotations

import json

import rclpy
from rcl_interfaces.msg import ParameterDescriptor
from rclpy.node import Node
from std_msgs.msg import String

from .find_location import Nav, SearchStatus


class AddressResolver(Node):
    """监听 `/goal_class` 话题，检索 `objectInfo.json` 并向 `/target_locations` 发布目标位置。"""

    def __init__(self, node_name: str = "address_resolver") -> None:
        super().__init__(node_name)
        self.get_logger().info(f"语义地址解析节点已启动: {node_name}")

        # 通过 ROS2 标准参数声明话题名称与语义地图索引路径，兼容 ros2 launch 与 --ros-args
        self.declare_parameter(
            "class_topic",
            "goal_class",
            ParameterDescriptor(
                name="class_topic",
                description="订阅目标语义类别名称的话题，默认: goal_class",
            ),
        )
        self.declare_parameter(
            "locations_topic",
            "target_locations",
            ParameterDescriptor(
                name="locations_topic",
                description="发布解析后目标坐标列表的话题，默认: target_locations",
            ),
        )
        self.declare_parameter(
            "json_path",
            "outputs/semantic_map/objectInfo.json",
            ParameterDescriptor(
                name="json_path",
                description="语义建图生成的 objectInfo.json 文件路径",
            ),
        )

        class_topic = str(self.get_parameter("class_topic").value)
        locations_topic = str(self.get_parameter("locations_topic").value)
        json_path = str(self.get_parameter("json_path").value)

        self.nav = Nav(json_path=json_path)
        self.get_logger().info(f"已绑定语义地图索引文件: {json_path}")

        self.command_sub = self.create_subscription(
            String, class_topic, self.command_callback, 10
        )
        self.response_pub = self.create_publisher(String, locations_topic, 10)

    def command_callback(self, msg: String) -> None:
        """收到目标类别名称后查询实例坐标，并打包带时间戳的 JSON 响应发布。"""
        try:
            self.nav.set_target(msg.data)
            locations, status = self.nav.find()

            ros_time = self.get_clock().now()
            timestamp = ros_time.nanoseconds * 1e-9
            payload = {
                "timestamp": timestamp,
                "query_class": msg.data,
                "status": status,
                "targets": locations,
            }

            response = String()
            response.data = json.dumps(payload, ensure_ascii=False)
            self.response_pub.publish(response)
            self.get_logger().info(
                f"收到查询指令 [{msg.data}] -> status={status}, 命中实例数={len(locations)}"
            )
        except Exception as exc:
            self.get_logger().error(f"解析语义目标 [{msg.data}] 时发生异常: {exc}")
            err_msg = String()
            err_msg.data = json.dumps(
                {
                    "timestamp": self.get_clock().now().nanoseconds * 1e-9,
                    "query_class": msg.data,
                    "status": int(SearchStatus.ERROR),
                    "targets": [],
                },
                ensure_ascii=False,
            )
            self.response_pub.publish(err_msg)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = AddressResolver("address_resolver")
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
