"""ROS2 ament_python 功能包安装配置。"""

import os
from glob import glob
from setuptools import find_packages, setup

package_name = "semantic_nav_py"

setup(
    name=package_name,
    version="1.0.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
        (os.path.join("share", package_name, "launch"), glob("launch/*.launch.py")),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="SemanticMap Maintainer",
    maintainer_email="maintainer@example.com",
    description="ROS2 语义导航地址解析与目标发布控制功能包",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "navigation_controller = semantic_nav_py.navigation_controller:main",
            "goal_class_publisher = semantic_nav_py.goal_class_publisher:main",
            "address_resolver = semantic_nav_py.address_resolver:main",
        ],
    },
)
