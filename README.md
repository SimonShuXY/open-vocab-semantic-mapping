# Open-Vocabulary 3D Semantic Mapping & ROS2 Navigation

基于 **Grounded-SAM（GroundingDINO + SAM）**、**鱼眼/针孔相机与激光点云跨模态投影融合**、**多视角投票建图**及 **ROS2 语义导航** 的三维开放词汇语义建图与检索项目。

项目支持在 **ScanNet 离线针孔数据集** 与 **移动机器人（双侧鱼眼相机 + 激光雷达 + 里程计）录包数据** 上构建带 3D 实例包围盒、代表性多视角图像及语义索引的三维地图，并支持通过 **2D 语义栅格**、**本地大模型（Ollama）自然语言指令** 或 **ROS2 话题** 检索目标空间位置。

---

## 系统架构与数据流

```mermaid
flowchart TD
    subgraph Input["多模态传感器输入"]
        PCD["全局激光点云 (.pcd / .ply)"]
        TF["里程计位姿序列 (_tf/*.txt)"]
        IMG["鱼眼 / 针孔图像序列 (*.jpg)"]
        CALIB["相机内外参标定 (calibration.json / txt)"]
    end

    subgraph Seg["1. 2D 开放词汇分割 (semantic_map/perception)"]
        KF["里程计增量关键帧筛选 (Δd > 0.2m 或 Δθ > 5°)"]
        GD["GroundingDINO 开放词汇检测"]
        ROI["ROI 视野裁剪过滤"]
        SAM["SAM 像素级掩码分割与落盘"]
    end

    subgraph Map3D["2. 3D 跨模态投影融合 (semantic_map/mapping)"]
        RIG["CameraRig 外参链 + 鱼眼/针孔投影与深度去重"]
        DFILT["2D 连通域面积过滤 + 均值深度背景剔除"]
        VOTE["多视角多数投票融合 + 地面高度标注 + 3D DBSCAN 去噪"]
    end

    subgraph Inst["3. 实例提取与视角优选 (instance_extractor.py)"]
        BBOX["前景目标 3D DBSCAN 聚类 (AABB / OBB)"]
        TOPK["覆盖率(0.7) + 中心度(0.3) Top-K 最佳观测视角筛选"]
        OUT["输出 semanticply.ply 与 objectInfo.json"]
    end

    subgraph Query["4. 语义检索与 ROS2 导航 (semantic_map/query & ros2_ws)"]
        GRID["2D 语义栅格投影 + 最大连通域质心检索"]
        LLM["Ollama LLM 自然语言目标解析"]
        ROS["ROS2 semantic_nav_py (/goal_class -> /target_locations)"]
    end

    TF --> KF
    IMG --> KF
    KF --> GD --> ROI --> SAM
    PCD --> RIG
    CALIB --> RIG
    SAM --> DFILT
    RIG --> DFILT --> VOTE --> BBOX --> TOPK --> OUT
    OUT --> GRID
    OUT --> LLM
    OUT --> ROS
```

---

## 目录结构

```text
open-vocab-semantic-mapping/
├── configs/
│   ├── robot_d1.yaml               # 机器人双侧鱼眼 + LiDAR 默认配置（含详细参数注释）
│   └── scannet.yaml                # ScanNet 离线针孔数据集配置模板
├── scripts/
│   └── build_semantic_map.py       # 端到端三维语义建图主入口
├── semantic_map/                   # 核心 Python 算法包
│   ├── config.py                   # dataclass 配置结构与 YAML/JSON 加载器
│   ├── perception/
│   │   └── grounded_sam.py         # GroundingDINO + SAM 开放词汇分割封装
│   ├── mapping/
│   │   ├── camera_model.py         # 鱼眼/针孔内外参链、ROS2 TF 解析与统一投影器
│   │   ├── map_builder.py          # 关键帧抽帧、二分时间戳同步、深度去噪与多视角投票
│   │   └── instance_extractor.py   # 3D 实例 DBSCAN、Top-K 最佳视角筛选与 3D 框重投影
│   └── query/
│       ├── llm_client.py           # 兼容 OpenAI / Ollama 协议的 LLM 与 VLM 客户端
│       └── semantic_search.py      # 2D 语义栅格检索与自然语言指令查询工具
├── ros2_ws/                        # ROS2 语义导航工作空间
│   ├── scripts/                    # 单节点启动脚本
│   └── src/semantic_nav_py/        # ament_python 功能包（含 launch 文件与三个节点）
├── tools/                          # 离线调试与可视化辅助脚本
│   ├── color_palette.py            # tab20c 离散语义标签颜色对照表
│   ├── check_gray_range.py         # PNG 掩码灰度范围检查工具
│   ├── gray_distribution.py        # 图像分块灰度统计热力图
│   └── media_viewer.py             # 相机序列帧播放与点云高度/法线可视化
└── tests/                          # 单元测试套件（支持无 GPU 环境快速回归测试）
```

---

## 环境安装

### 1. 基础 Python 依赖

建议使用 Python 3.8–3.11 虚拟环境（Conda / venv）：

```bash
pip install -r requirements.txt
```

### 2. 安装 GroundingDINO 与 Segment Anything（第三方依赖）

本仓库已剥离大体积第三方源码，可通过 pip 安装或按需克隆官方仓库：

```bash
# 安装 Segment Anything
pip install git+https://github.com/facebookresearch/segment-anything.git

# 克隆并安装 GroundingDINO（CUDA 环境）
mkdir -p third_party
git clone https://github.com/IDEA-Research/Grounded-Segment-Anything.git third_party/Grounded-Segment-Anything
pip install --no-build-isolation -e third_party/Grounded-Segment-Anything/GroundingDINO
```

下载预训练权重并放置到 `./checkpoints/`（或在配置文件中修改路径）：
- `groundingdino_swint_ogc.pth`
- `sam_vit_h_4b8939.pth`

---

## 快速使用

### 1. 修改配置文件

根据传感器与数据集类型，编辑 [configs/robot_d1.yaml](configs/robot_d1.yaml) 或 [configs/scannet.yaml](configs/scannet.yaml)，核对：
- 点云（`.pcd` / `.ply`）、位姿目录、左右相机图像目录及 `calibration.json` 路径；
- `base_to_lidar` 与 `lidar_to_left_cam` 外参标定矩阵；
- `semantics.name_to_value` 预设场景类别字典。

### 2. 运行三维语义建图

```bash
# 使用默认机器人鱼眼配置建图
python scripts/build_semantic_map.py --config configs/robot_d1.yaml

# 无头服务器环境（禁用 Open3D 弹窗）并命令行临时覆盖输入路径
python scripts/build_semantic_map.py \
  --config configs/robot_d1.yaml \
  --pcd-path ./data/global_map.pcd \
  --output-result-dir ./outputs/run1 \
  --no-vis
```

运行完成后将在 `output_result_dir` 下生成：
- `semanticply.ply`：包含 `(x, y, z, semantic)` 属性的二进制三维语义点云；
- `objectInfo.json`：按前景类别汇总的 3D 实例索引（包含 `ID`、`class`、`location(xyz)`、`bbox2D`、`bbox3D` 与 Top-K 代表视角图像路径）；
- `<class_name>/box<i>/`：各实例的 `bbox.json`、Top-K 原始图像、掩码、位姿及带 3D 包围盒线框的重投影图。

### 3. 语义目标查询（LLM / 2D 栅格）

```bash
# 模式 A：调用本地 Ollama（需先启动 ollama serve 并拉取 llama3.2-vision）解析自然语言指令
python -m semantic_map.query.semantic_search \
  --config configs/robot_d1.yaml \
  --mode llm \
  --query "go to the red fire box"

# 模式 B：将 semanticply.ply 压缩至 2D 语义栅格并定位目标最大连通域质心
python -m semantic_map.query.semantic_search \
  --config configs/robot_d1.yaml \
  --mode grid \
  --query "chair"
```

### 4. 编译与启动 ROS2 语义导航功能包

```bash
cd ros2_ws
colcon build --packages-select semantic_nav_py
source install/setup.bash

# 方式一：使用 launch 文件一键启动三节点
ros2 launch semantic_nav_py semantic_nav.launch.py \
  json_path:=/abs/path/to/outputs/semantic_map/objectInfo.json \
  goal_class:="red fire box"

# 方式二：单独启动地址解析节点并动态指定 objectInfo.json
ros2 run semantic_nav_py address_resolver \
  --ros-args -p json_path:=/abs/path/to/outputs/semantic_map/objectInfo.json
```

### 5. 离线调试工具与单元测试

```bash
# 运行全部单元测试（纯 CPU 环境即可执行）
python3 -m unittest discover -s tests -v

# 检查语义掩码灰度值范围
python tools/check_gray_range.py outputs/masks/left/mask

# 查看 tab20c 离散语义颜色对照表
python tools/color_palette.py
```

---

## 工程规范化与关键修复记录

相较早期实习原型脚本，当前版本完成了以下整理与 Bug 修复（严格保留原始核心算法流程）：
- **架构与配置解耦**：剥离 275MB 第三方源码与内网配置，全部硬编码路径、内外参矩阵、ROI 及聚类参数统一收敛至 YAML/JSON 配置文件。
- **统一相机几何投影链**：新增 `CameraRig`，修复原 `bbox3D.py` 中 3D 包围盒回投图像时缺失 `base2lidar / lidar2cam` 外参链、硬编码针孔内参以及后方顶点（`Z <= 0`）投影反转画错线的问题。
- **时间戳匹配提速与保护**：采用 `TimestampIndex` 二分查找替代每帧重复 `os.listdir` 扫描，并支持 `max_time_diff` 失步保护。
- **修复多处边界异常**：修复 `grounded_sam.py` 同一帧图像重复读盘导致的 EXIF 方向不一致、修复 `search.py` 字符串清洗未赋回导致的 `KeyError` 与空列表 `IndexError`、修复 `address_resolver.py` 在 ROS2 节点内混用 `argparse` 导致 `--ros-args` 启动失败的问题。

---

## 后续演进与双路线开发规划（v2）

详细的下一步双路线优化技术方案（面向公开数据集评测与双线并行分支开发）已整理至 [docs/next_stage_optimization_plan.md](docs/next_stage_optimization_plan.md)：

- **路线 A（离线全局点云深度语义建图）**：基于 `ScanNet v2 (20/200)` / `Replica` / `Matterport3D` / `3DSSG` / `ScanRefer & Nr3D`（及 `S3DIS` 纯几何与 `ScanNet++` 鱼眼扩展），升级法线约束 RANSAC 平面分解 + 3D Superpoints + Z-Buffer 可见性投影，构建“楼层—房间—物体”层次化 3D 场景图（CLIP/DINOv2/VLM 富属性节点 + 几何与 SoM-VLM 双阶段空间关系确认），支撑复杂多模态检索。
- **路线 B（在线单帧点云精准增量建图）**：严格**脱离全局点云**，基于 `Replica` / `ScanNet v2`（含虚拟稀疏采样）/ `nuScenes v1.0-mini` / `SemanticKITTI`（及 `ScanNet++` 扩展），通过单帧地面剥离与 MAD 飞点过滤、双层对象中心地图（稀疏背景体素 Raycasting + 独立实例对象池）、匈牙利匹配 + 2D 共视排斥（`cannot_link`）与贝叶斯语义更新，实现低实例粘连、高精度的在线语义建图。

### 版本存档隔离与分支规范

为保证实习期原始基线代码完整可追溯，后续所有 v2 开发与原始代码严格隔离：

- `archive/v1-internship-baseline`（及标签 `v1.0.0-internship-baseline`）：**永久冻结**的实习期原始规范化代码存档，不合入后续算法迭代。
- `main`：主干分支，维护技术方案文档及经验证的稳定共享模块。
- 建议并行特性分支：公共数据/评测底座 `feat/shared-datasets-eval`、离线场景图路线 `feat/offline-scene-graph`、在线单帧建图路线 `feat/online-single-frame`。

如需随时切回原始实习代码基线：

```bash
git checkout v1.0.0-internship-baseline
```

---

## License

本项目采用 [MIT License](LICENSE) 开源许可。
