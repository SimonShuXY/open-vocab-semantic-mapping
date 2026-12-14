# 路线 B（在线单帧点云增量精准建图）代码框架与开发 Pipeline 方案

> **分支与隔离说明**：本文档及对应代码均位于独立特性分支 `feat/online-single-frame`，**完全不改动** `archive/v1-internship-baseline`（标签 `v1.0.0-internship-baseline`）及 `main` 上的任何 v1 原始源码。  
> **核心硬约束**：建图流水线全程严格禁止读取或访问全局点云，仅逐帧消费 `(RGB_t, LocalPointCloud_t, Pose_t)`，实现**高稳定性、高语义准确率、极低实例粘连率**的增量式 3D 语义与实例建图。

---

## 一、 模块依赖 DAG 与流式 Pipeline 数据流

```mermaid
flowchart TD
    subgraph Config["1. 配置层"]
        CFG["semantic_map/online/config.py + configs/online_scannet.yaml & online_lidar.yaml"]
    end

    subgraph Data["2. 流式数据集层 (禁止暴露全局点云)"]
        DS_BASE["semantic_map/datasets/base.py (FramePacket / SparseLiDARSimulator / Synthetic)"]
        DS_REAL["scannet.py / replica.py / lidar_datasets.py"]
    end

    subgraph Percep["3. 无标签粘连 2D 实例分割前端 (Stage B1)"]
        SEG["semantic_map/perception/online_segmenter.py (Token区间归类 / 跨类NMS / NPZ缓存)"]
    end

    subgraph OnlineCore["4. 路线 B 核心 3D 增量建图引擎 (Stage B2-B6)"]
        CLEAN["frame_cleaner.py (测距裁剪 / 单帧法线RANSAC去地 / 掩码腐蚀 / MAD去飞点 / 主簇)"]
        ASSOC["instance_associator.py (体素双向重合 / 匈牙利匹配 / 2D共视Cannot-Link / 体积门控)"]
        DMAP["dual_layer_map.py (底层稀疏背景体素+Raycasting / 上层独立实例对象池 / 贝叶斯+三态生命周期)"]
        MAPPER["online_mapper.py (里程计关键帧门控 / 流水线编排 / 耗时与翻转率埋点 / 产物导出)"]
    end

    subgraph EvalCLI["5. 评测与一键开发 Pipeline"]
        EVAL["semantic_map/eval/metrics_mapping.py (3D mIoU / AP@25 / AP@50 / 粘连率 / 分裂率)"]
        CLI["scripts/run_online_mapping.py"]
        TEST["tests/test_track_b_online_pipeline.py"]
    end

    CFG --> MAPPER
    DS_BASE --> DS_REAL
    DS_REAL -->|"FramePacket (单帧RGB+单帧点云+位姿)"| MAPPER
    SEG -->|"List[InstanceMask2D] (独立2D实例掩码)"| MAPPER
    MAPPER --> CLEAN
    CLEAN -->|"CleanedFrameBundle (地面/背景/观测实例)"| ASSOC
    CLEAN -->|"ground / background / ray_endpoints"| DMAP
    ASSOC <-->|"查询活跃实例 / 写入cannot_link与增量更新"| DMAP
    DMAP -->|"online_semantic_instance.ply + objectInfo.json"| EVAL
    DS_BASE -.->|"仅评测期读取 EvaluationGroundTruth"| EVAL
    CLI --> MAPPER
    CLI --> EVAL
    TEST --> MAPPER
    TEST --> EVAL
```

---

## 二、 逐文件代码架构、功能、前后依赖与预期结果清单

下表精确列出路线 B 全部 **14 个新增代码/配置文件**的职责边界、依赖关系与验收预期，便于在本地 Mac 与远程 Colab / RTX 4090 / 5090 间高效迭代：

### 2.1 配置层

| 代码文件 | 核心类 / 符号 | 上游依赖 | 下游消费者 | 实现功能 | 预期结果 / 验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [semantic_map/online/config.py](../semantic_map/online/config.py) | `OnlineMappingConfig`, `load_online_config` | 标准库 `dataclasses`, `json`（可选 `PyYAML`） | `online_mapper.py`, `run_online_mapping.py` | 统一管理数据集、分割前端、关键帧、单帧净化、双层体素、防粘连关联、生命周期、类别字典与导出 9 组参数 | 支持 YAML/JSON 热加载与字段合法性校验，零硬编码路径 |
| [configs/online_scannet.yaml](../configs/online_scannet.yaml) | 室内 RGB-D 预设配置 | 无 | `run_online_mapping.py` | 适配 `ScanNet v2` / `Replica`：测距 `0.3–4.5m`、实例体素 `3cm`、背景体素 `5cm`、支持虚拟稀疏采样开关与 `.npz` 缓存 | 开箱适配室内 RGB-D 单帧流与 HF GroundingDINO + SAM 2 |
| [configs/online_lidar.yaml](../configs/online_lidar.yaml) | 室外稀疏 LiDAR 预设配置 | 无 | `run_online_mapping.py` | 适配 `SemanticKITTI` / `nuScenes v1.0-mini`：测距 `0.5–20m`、实例体素 `10cm`、小腐蚀半径 `1px`、动态车/人类别 | 开箱适配稀疏单帧激光雷达扫描与动态目标清理 |

### 2.2 流式公开数据集适配层（严格物理隔离全局点云）

| 代码文件 | 核心类 / 符号 | 上游依赖 | 下游消费者 | 实现功能 | 预期结果 / 验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [semantic_map/datasets/base.py](../semantic_map/datasets/base.py) | `FramePacket`, `EvaluationGroundTruth`, `OnlineDatasetAdapter`, `depth_to_local_pointcloud`, `SparseLiDARSimulator`, `SyntheticAdjacentChairsDataset` | `numpy`, `camera_model.py` | 所有真实数据集适配器、`online_mapper.py`, `metrics_mapping.py` | ① 统一单帧数据契约（不含全局点云）；② 深度图向量化反投影；③ 16/32/64 线室内虚拟稀疏 LiDAR 采样器；④ 内置“地板 + 后墙 + 相距仅 6cm 的两把紧邻椅子 + 书桌 + 动态行人”12 帧零下载合成压测集 | 无需外部数据与 GPU 即可逐帧生成带位姿、深度、RGB 与独立真值的流式输入 |
| [semantic_map/datasets/scannet.py](../semantic_map/datasets/scannet.py) | `ScanNetOnlineAdapter` | `datasets/base.py`, `cv2` | `datasets/__init__.py`, `run_online_mapping.py` | 读取标准 ScanNet 目录（`color/depth/pose/intrinsic`），对齐 RGB 与深度分辨率并逐帧反投影为单帧点云；`load_eval_ground_truth()` 仅评测期读取标注 PLY | 在 `scene0000_00` 上流式输出与深度对齐的 `FramePacket` |
| [semantic_map/datasets/replica.py](../semantic_map/datasets/replica.py) | `ReplicaOnlineAdapter` | `datasets/base.py`, `cv2` | `datasets/__init__.py` | 读取 Replica（NICE-SLAM / ConceptGraphs 格式：`results/`, `traj.txt`, `cam_params.json`）逐帧流式输出 | 支持 Colab 快速消融，无缝叠加 `SparseLiDARSimulator` |
| [semantic_map/datasets/lidar_datasets.py](../semantic_map/datasets/lidar_datasets.py) | `SemanticKITTIOnlineAdapter`, `NuScenesMiniOnlineAdapter` | `datasets/base.py`, `cv2`（nuScenes 延迟导入 `nuscenes-devkit`） | `datasets/__init__.py` | 读取单帧 LiDAR `.bin` 与对应相机 RGB，自动解算 `T_cam_lidar` 与 `T_world_lidar` 位姿链 | 零改动接入路线 B 后端，检验稀疏单帧激光与动态车/人清理 |
| [semantic_map/datasets/__init__.py](../semantic_map/datasets/__init__.py) | `build_online_dataset` | 上述 4 个数据模块 | `run_online_mapping.py` | 统一工厂函数，按配置名称与可选 `simulate_sparse_beams` 实例化数据集 | 命令行一个 `--dataset` 参数自由切换 5 类数据源 |

### 2.3 无标签粘连 2D 实例分割前端（Stage B1）

| 代码文件 | 核心类 / 符号 | 上游依赖 | 下游消费者 | 实现功能 | 预期结果 / 验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [semantic_map/perception/online_segmenter.py](../semantic_map/perception/online_segmenter.py) | `InstanceMask2D`, `assign_labels_by_phrase_spans`, `class_agnostic_nms`, `extract_lightweight_appearance_feature`, `SyntheticDebugSegmenter`, `CachedMaskSegmenter`, `HFGroundingSAMSegmenter`, `YOLOWorldSAMSegmenter`, `build_online_segmenter` | `datasets/base.py`, `online/config.py`, `cv2`（GPU 后端延迟导入 `transformers`/`ultralytics`/`sam2`） | `online_mapper.py`, `frame_cleaner.py` | ① 输出独立 `InstanceMask2D` 列表（附带 `is_border_truncated` 截断标志与 L2 外观特征）；② 按 `.` 分隔 Token 区间独立归类 + 跨类 NMS 彻底根治 `'cabinet desk'` 粘连；③ `.npz` 掩码缓存装饰器；④ 纯 PyTorch 免 C++ 编译后端兼容 Colab / 5090 | 单测 100% 消除复合标签粘连；开启缓存后二次调优 3D 建图无需 GPU、耗时降至毫秒级 |

### 2.4 路线 B 核心 3D 在线增量建图引擎（Stage B2–B6）

| 代码文件 | 核心类 / 符号 | 上游依赖 | 下游消费者 | 实现功能 | 预期结果 / 验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [semantic_map/online/frame_cleaner.py](../semantic_map/online/frame_cleaner.py) | `SingleFrameObservation`, `CleanedFrameBundle`, `segment_ground_single_frame_ransac`, `keep_largest_voxel_component`, `FrameCleaner` | `datasets/base.py`, `online/config.py`, `online_segmenter.py` | `instance_associator.py`, `dual_layer_map.py`, `online_mapper.py` | ① 有效测距裁剪；② 世界系重力法向量约束单帧 RANSAC 地面剥离；③ 分辨率自适应掩码向内腐蚀 + MAD 深度主峰去背景飞点 + 26-邻域体素最大主簇保留；④ 原始前景掩码内边缘点绝不污染静态墙面背景 | 单帧净化耗时 `< 10ms`；有效剥离 >95% 地面点并干净切除后方墙面飞点，不形成假墙面光环 |
| [semantic_map/online/dual_layer_map.py](../semantic_map/online/dual_layer_map.py) | `SparseBackgroundVoxelMap`, `InstanceTrackState`, `InstanceNode`, `DualLayerSemanticMap` | `online/config.py`, `frame_cleaner.py` | `instance_associator.py`, `online_mapper.py`, `metrics_mapping.py` | ① 底层稀疏背景体素图 + 3D DDA Raycasting 自由空间雕刻；② 上层独立 `InstanceNode` 对象池（体素均值存储、质量加权贝叶斯类别更新、视觉特征滑动均值、Top-3 视角、`cannot_link_ids`）；③ 三态生命周期（`TENTATIVE/CONFIRMED/PRUNED`）与周期性碎片吸收/粗尺度断层拆分；④ 导出二进制 `online_semantic_instance.ply` 与 ROS2 兼容 `objectInfo.json` | 紧邻 6cm 双椅绝不合并；离场动态行人被 Raycasting 自动清理为 `PRUNED`；产物直接被现有 ROS2 `Nav.find()` 解析 |
| [semantic_map/online/instance_associator.py](../semantic_map/online/instance_associator.py) | `compute_voxel_overlap`, `compute_mask_iou_2d`, `InstanceAssociator` | `online/config.py`, `frame_cleaner.py`, `dual_layer_map.py`, `scipy.optimize` | `online_mapper.py` | ① 27-邻域体素双向重合度计算；② 几何+外观+语义混合相似度矩阵与匈牙利一对一匹配；③ 护栏 1（同帧不重叠 2D 掩码双向写入 `cannot_link`）+ 护栏 2（合并体积暴增门控） | 跨帧一对一稳定关联，阻断相邻同类别物体的“滚雪球”误粘连 |
| [semantic_map/online/online_mapper.py](../semantic_map/online/online_mapper.py) | `OnlineMappingStats`, `OnlineSemanticMapper` | `map_builder.is_keyframe`, `frame_cleaner.py`, `instance_associator.py`, `dual_layer_map.py`, `online_segmenter.py` | `run_online_mapping.py`, `test_track_b_online_pipeline.py` | 编排 `step(frame)` 流式单帧处理（支持未来直连 ROS2 订阅）与 `run_dataset()` 序列回放；全阶段耗时、FPS、标签翻转率埋点与可选 Rerun `.rrd` 录屏 | 输出 `online_semantic_instance.ply`、`objectInfo.json`、`run_stats.json` |

### 2.5 量化评测、CLI 入口与回归测试层

| 代码文件 | 核心类 / 符号 | 上游依赖 | 下游消费者 | 实现功能 | 预期结果 / 验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [semantic_map/eval/metrics_mapping.py](../semantic_map/eval/metrics_mapping.py) | `MappingEvalReport`, `evaluate_semantic_and_instance_map` | `datasets/base.py`, `scipy.spatial.cKDTree` | `run_online_mapping.py`, `test_track_b_online_pipeline.py` | KDTree 对齐预测点云至真值，计算 3D `mIoU`、`mAcc`、各类 IoU、`AP@25`、`AP@50`、**实例粘连率（`merge_rate`）**与**实例分裂率（`split_rate`）** | 客观量化每次算法改动的语义精度与抗粘连收益 |
| [scripts/run_online_mapping.py](../scripts/run_online_mapping.py) | CLI 主入口 `main()` | `datasets`, `online`, `perception`, `eval` | 开发者终端 / Colab / 服务器批跑脚本 | 一键配置化运行全部数据源、分割后端、虚拟稀疏仿真与自动量化评测 | 单条命令完成“建图 → 导出 → 评测”全闭环 |
| [tests/test_track_b_online_pipeline.py](../tests/test_track_b_online_pipeline.py) | `TestTrackBOnlinePipeline` | 路线 B 全模块 + ROS2 `find_location.Nav` | CI / 本地回归测试 | 覆盖 Token 区间去粘连、跨类 NMS、单帧去地、稀疏采样、`.npz` 缓存往返及 2px 掩码溢出下的端到端双椅防粘连与动态清理压测 | 全套 20 项单测（含原有 16 项 v1 测试）100% 通过 |

---

## 三、 标准化开发与验证 Pipeline（SOP）

### Stage 0：本地零依赖端到端防粘连压测（Mac CPU 立即可跑）

用于每次改动 3D 净化、关联、Raycasting 或生命周期逻辑后的**秒级回归验证**：

```bash
# 1. 运行全仓库单元测试（v1 基线 16 项 + 路线 B 4 项 = 20 项）
python3 -m unittest discover -s tests -v

# 2. 运行内置“紧邻双椅 6cm + 书桌 + 动态行人”端到端建图与评测
python3 scripts/run_online_mapping.py \
  --dataset synthetic \
  --segmenter synthetic \
  --output-dir outputs/track_b_synthetic \
  --evaluate
```

**当前框架实测基线结果（CPU 纯 Python）**：
- **稠密单帧模式**：`confirmed_instances = 3`（精确还原 2 把紧邻椅子 + 1 张书桌，动态行人 100% 清理）、`AP@25 = 1.000`、`AP@50 = 1.000`、`merge_rate = 0.0`、`split_rate = 0.0`、`label_flip_rate = 0.0`、`13.3 FPS`（`75.3 ms/frame`）。

### Stage 1：室内虚拟 32 线稀疏 LiDAR 压测

在稠密室内场景上模拟 32 线稀疏激光单帧输入，提前暴露稀疏点云的漏关联与飞点问题：

```bash
python3 scripts/run_online_mapping.py \
  --dataset synthetic \
  --segmenter synthetic \
  --simulate-sparse-beams 32 \
  --output-dir outputs/track_b_sparse32 \
  --evaluate
```

**当前框架实测基线结果**：`confirmed_instances = 3`、`merge_rate = 0.0`、`split_rate = 0.0`、`label_flip_rate = 0.0`、`37.1 FPS`（`26.9 ms/frame`）。

### Stage 2：Colab / 远程 4090 & 5090 真实室内数据集（ScanNet / Replica）两段式高效调参

推荐采用 **“GPU 跑一次分割存 `.npz` 缓存 → 多次纯 CPU 秒级消融调参”** 的两段式工作流：

```bash
# 第 1 步（GPU 节点执行一次）：运行免编译 HuggingFace GroundingDINO + SAM 2，自动缓存每帧独立 2D 掩码
python3 scripts/run_online_mapping.py \
  --config configs/online_scannet.yaml \
  --dataset scannet \
  --scene-dir ./data/scannet/scene0000_00 \
  --segmenter hf_grounding_sam \
  --mask-cache-dir ./outputs/cache/scene0000_masks \
  --output-dir ./outputs/scannet_run1 \
  --evaluate

# 第 2 步（后续调参秒级复用缓存，无需重复跑大模型）：
python3 scripts/run_online_mapping.py \
  --config configs/online_scannet.yaml \
  --dataset scannet \
  --scene-dir ./data/scannet/scene0000_00 \
  --segmenter cached \
  --mask-cache-dir ./outputs/cache/scene0000_masks \
  --output-dir ./outputs/scannet_tune_v2 \
  --evaluate
```

### Stage 3：真实稀疏单帧 LiDAR 与动态场景压测（nuScenes v1.0-mini / SemanticKITTI）

```bash
# SemanticKITTI 序列验证（单帧 64 线 LiDAR + 动态车辆/行人 Raycasting 清理）
python3 scripts/run_online_mapping.py \
  --config configs/online_lidar.yaml \
  --dataset semantickitti \
  --scene-dir ./data/semantickitti/sequences/00 \
  --segmenter yolo_world_sam \
  --max-frames 200 \
  --output-dir ./outputs/kitti_seq00
```

### Stage 4：无缝回接 ROS2 导航验证

路线 B 导出的 `objectInfo.json` 与现有 `ros2_ws/src/semantic_nav_py` 协议 100% 兼容，直接验收下游检索闭环：

```bash
ros2 launch semantic_nav_py semantic_nav.launch.py \
  json_path:=/abs/path/to/outputs/scannet_run1/objectInfo.json \
  goal_class:="chair"
```

---

## 四、 路线 B 后续迭代优化 Backlog（按收益排序）

当前基础框架与全链路 Pipeline 已可运行并验证通过，下一步在真实公开数据集（`ScanNet` / `Replica` / `nuScenes-mini` / `SemanticKITTI`）上调优时，建议按以下顺序逐项推进并记录消融对照表：

| 迭代项 | 目标模块 | 改进内容 | 预期收益 |
| :---: | :--- | :--- | :--- |
| **B-Opt-1** | `online_segmenter.py` | 将外观特征从 32 维 HSV 直方图升级为 **MobileCLIP / SigLIP** 区域视觉嵌入（GPU 可用时自动启用） | 显著提升光照变化与遮挡下同类别多实例的跨帧关联准确率 |
| **B-Opt-2** | `online_segmenter.py` | 接入 **SAM 2 Video / Streaming Memory**，利用历史帧提示跨帧跟踪 2D 实例 ID | 降低单帧检测漏检导致的 `Tentative` 碎片，提升帧率与 `AP@50` |
| **B-Opt-3** | `frame_cleaner.py` | 室外稀疏 LiDAR 模式接入 `pypatchworkpp` 替代单平面 RANSAC | 解决 SemanticKITTI / nuScenes 上下坡与路沿场景的地面过切/欠切 |
| **B-Opt-4** | `dual_layer_map.py` | 使用 NumPy 向量化 / Numba 加速 3D DDA Raycasting 与体素邻域查询，并加入单实例最终 SOR 离群点精修 | 将室内稠密单帧后端耗时从 `~75ms` 压降至 `< 15ms`（60+ FPS 后端） |
| **B-Opt-5** | `ros2_ws/src/semantic_nav_py` | 新增 `online_mapping_node.py`，订阅同步的 `/rgb` + `/points` + `/tf`，实时调用 `OnlineSemanticMapper.step()` 并发布 RViz Marker | 完成从公开数据集验证到四轮足机器人实车在线建图的最后一公里 |
