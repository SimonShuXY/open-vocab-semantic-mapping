"""ROS2 语义导航三节点一键启动 Launch 文件。

使用示例：
    ros2 launch semantic_nav_py semantic_nav.launch.py \\
        json_path:=/abs/path/to/objectInfo.json \\
        goal_class:="red fire box"
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description() -> LaunchDescription:
    """组装地址解析、导航控制与测试目标发布三个 ROS2 节点。"""
    json_path_arg = DeclareLaunchArgument(
        "json_path",
        default_value="outputs/semantic_map/objectInfo.json",
        description="语义建图生成的 objectInfo.json 路径",
    )
    goal_class_arg = DeclareLaunchArgument(
        "goal_class",
        default_value="red fire box",
        description="默认发布的目标语义类别名称",
    )

    resolver_node = Node(
        package="semantic_nav_py",
        executable="address_resolver",
        name="address_resolver",
        output="screen",
        parameters=[{"json_path": LaunchConfiguration("json_path")}],
    )
    controller_node = Node(
        package="semantic_nav_py",
        executable="navigation_controller",
        name="navigation_controller",
        output="screen",
    )
    publisher_node = Node(
        package="semantic_nav_py",
        executable="goal_class_publisher",
        name="goal_class_publisher",
        output="screen",
        parameters=[{"goal_class": LaunchConfiguration("goal_class")}],
    )

    return LaunchDescription(
        [
            json_path_arg,
            goal_class_arg,
            resolver_node,
            controller_node,
            publisher_node,
        ]
    )
