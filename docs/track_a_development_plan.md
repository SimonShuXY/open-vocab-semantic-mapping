# 路线 A 开发方案与工程流水线说明书（离线全局点云深度语义建图与 3D 场景图）

> **所属分支**：`feat/offline-scene-graph`（与永久冻结的 `archive/v1-internship-baseline` / `v1.0.0-internship-baseline` 严格隔离）  
> **配套配置**：[configs/track_a_offline_sg.yaml](../configs/track_a_offline_sg.yaml)  
> **一键运行**：`python3 scripts/run_offline_pipeline.py --synthetic`（无 GPU 冒烟） / `--config configs/track_a_offline_sg.yaml`（真实数据集）

---

## 一、 路线 A 端到端开发流水线（DAG 与断点缓存）

为了支持在 **Colab / 远程 RTX 4090 & 5090** 上高效迭代（调优后端房间切分、空间关系或检索策略时，无需反复重跑沉重的 2D 检测分割模型），路线 A 设计为**五阶段松耦合、可断点续跑的缓存式开发流水线**：

```mermaid
flowchart TD
    DS["DatasetAdapter (ScanNet / Replica / MP3D / S3DIS / Synthetic)"] --> S1
    DS --> S2
    DS --> S3
    DS --> S4

    subgraph S1["Stage A1: 全局几何分解 (stage1_geometry.py)"]
        S1_OP["体素下采样 -> 法线估计 -> 法线约束 RANSAC 地面/天花板/墙体 -> 3D Superpoints"]
        S1_CACHE[("cache/stage1_geometry.npz + stage1_walls.json")]
        S1_OP --> S1_CACHE
    end

    subgraph S2["Stage A2: 可见性投影与物体聚类 (stage2_visibility.py)"]
        S2_OP["2D 独立实例分割 -> 保守 Z-Buffer Splatting -> 超点共视亲和度/Cannot-Link 聚类"]
        S2_CACHE[("cache/stage2_objects.json")]
        S2_OP --> S2_CACHE
    end

    subgraph S3["Stage A3: 多视角优选与多模态富化 (stage3_node_enrichment.py)"]
        S3_OP["质量+视角多样性 Top-K -> 紧致/上下文图归档 -> CLIP/DINOv2 融合 + VLM 属性卡片"]
        S3_CACHE[("views/ + cache/stage3_enriched/")]
        S3_OP --> S3_CACHE
    end

    subgraph S4["Stage A4: 房间切分与两阶段空间关系 (stage4_scene_graph.py)"]
        S4_OP["自由空间距离变换分水岭 -> 房间功能推理 -> 3D几何规则 + 共视帧 SoM-VLM 确认"]
        S4_OUT[("scene_graph.json + node_embeddings.npz + objectInfo.json + som_relations/")]
        S4_OP --> S4_OUT
    end

    subgraph S5["Stage A5: 多模态混合检索引擎 (stage5_retriever.py)"]
        S5_OP["开放词汇文本 | 以图搜物 | 子图空间指代 | 跨房间功能意图检索"]
    end

    subgraph EV["统一量化评测 (eval/metrics_3d.py & metrics_scene_graph.py)"]
        EV_OP["3D mIoU / AP@25 / AP@50 / 粘连率 / 关系 F1 / 指代 Acc@25 & Recall@K"]
    end

    S1_CACHE --> S2_OP
    S2_CACHE --> S3_OP
    S3_CACHE --> S4_OP
    S1_CACHE --> S4_OP
    S4_OUT --> S5_OP
    S4_OUT --> EV_OP
    S5_OP --> EV_OP
```

---

## 二、 逐文件开发清单（功能、预期产物与前后依赖矩阵）

### 2.1 统一数据集适配层（`semantic_map/datasets/`）

| 文件路径 | 核心类 / 函数 | 实现功能 | 上游依赖 | 下游消费方 | 预期输出与校验点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [base.py](../semantic_map/datasets/base.py) | `FramePacket`, `GlobalScenePacket`, `ReferQuerySample`, `BaseDatasetAdapter`, `depth_to_local_points`, `SparseLiDARSimulator` | 定义单帧与全局点云统一数据契约、深度图反投影与虚拟稀疏采样 | `camera_model.py` | 全部适配器、Stage A1–A4、评测器 | 严格隔离单帧流与全局真值；提供 `get_world_to_cam()` 统一坐标系 |
| [scannet.py](../semantic_map/datasets/scannet.py) | `ScanNetAdapter` | 读取 ScanNet v2 彩色帧、深度单帧点云、位姿、`*_vh_clean_2.ply` 全局点云、真值标签及 ScanRefer/Nr3D JSON | `base.py`, `open3d`, `plyfile` | `pipeline.py`, `eval` | 返回对齐的全局点云、合法 4x4 位姿帧流与对应场景的文本指代查询列表 |
| [replica.py](../semantic_map/datasets/replica.py) | `ReplicaAdapter` | 读取 Replica `results/frame*.jpg`、`depth*.png`、`traj.txt`、`cam_params.json` 与全局 Mesh | `base.py`, `open3d` | `pipeline.py` | 零漂移高精度室内 RGB-D 序列与干净全局点云 |
| [matterport3d.py](../semantic_map/datasets/matterport3d.py) | `Matterport3DAdapter` | 解析 MP3D `.conf` 相机参数、多视角 RGB-D 与 `region_segmentations/region*.ply`（自带 `gt_room_labels`） | `base.py`, `open3d` | `pipeline.py`, Stage A4 评测 | 带真实房间编号的多房间全局点云与去畸变多视角图像 |
| [s3dis.py](../semantic_map/datasets/s3dis.py) | `S3DISAdapter` | 读取 S3DIS `Area/Room/Annotations/*.txt` 彩色全局点云与语义/实例/房间真值（无 RGB 帧） | `base.py` | Stage A1 纯几何单元测试 | 仅用于离线调优法线 RANSAC 地面/墙体与 3D Superpoints |
| [synthetic.py](../semantic_map/datasets/synthetic.py) | `SyntheticIndoorDataset` | 内置双房间 5 物体（desk / monitor / chair / red fire box / black cabinet）合成室内场景与 Z-Buffer 渲染帧 | `base.py` | `run_offline_pipeline.py --synthetic`, `tests/` | 零外部下载、纯 CPU 2 秒跑通全流程并带真值关系与指代测试题 |

### 2.2 v2 共享感知与特征提取层（`semantic_map/perception/`）

| 文件路径 | 核心类 / 函数 | 实现功能 | 上游依赖 | 下游消费方 | 预期输出与校验点 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [open_vocab_2d.py](../semantic_map/perception/open_vocab_2d.py) | `Mask2DInstance`, `HFGroundedSAM2Segmenter`, `MockOpenVocabSegmenter`, `class_agnostic_nms` | 纯 PyTorch 免 C++ CUDA 编译 2D 实例分割（兼容 Colab / 4090 / 5090），内置标签规整与跨类 NMS | `datasets/base.py` | Stage A2 | 输出独立 `List[Mask2DInstance]`（带边界截断标记 `is_border_truncated`），零标签粘连 |
| [feature_extractor.py](../semantic_map/perception/feature_extractor.py) | `SigLIPDinoExtractor`, `DeterministicMockFeatureExtractor`, `l2_normalize` | 统一提取 CLIP/SigLIP 视觉与文本嵌入（同空间）及 DINOv2 外观向量 | `transformers` (GPU 模式) | Stage A3, Stage A4, Stage A5 | 输出单位范数 float32 向量，支持直接点积计算余弦相似度 |

### 2.3 路线 A 核心建图与场景图层（`semantic_map/offline/`）

| 文件路径 | 核心类 / 函数 | 实现功能 | 上游依赖 | 下游消费方 | 预期结果与验收标准 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| [schema.py](../semantic_map/offline/schema.py) | `GeometryDecompositionResult`, `ObjectNode`, `RoomNode`, `SpatialEdge`, `SceneGraph`, `RetrievalResult` | 定义全流程强类型契约、`.npz/.json` 断点缓存读写及 ROS2 `objectInfo.json` 兼容导出 | `numpy` | 全部 Stage A1–A5, `pipeline.py`, `eval/` | `SceneGraph.save()` 与 `load()` 无损往返；兼容旧版 `semantic_nav_py` |
| [stage1_geometry.py](../semantic_map/offline/stage1_geometry.py) | `GeometryDecomposer`, `fit_plane_ransac`, `estimate_normals_pca`, `voxel_downsample_arrays` | 体素下采样、法线估计、法线约束 RANSAC 提取地面/天花板与多墙体平面、3D Superpoints 区域生长 | `GlobalScenePacket` | Stage A2, Stage A4 | 地面/天花板/墙面精准剥离（替代 `z <= -0.6`），前景点聚合成贴合几何边界的超点 |
| [stage2_visibility.py](../semantic_map/offline/stage2_visibility.py) | `ZBufferVisibilityProjector`, `MultiViewObjectClusterer` | OpenCV `erode` 保守 Z-Buffer Splatting 剔除被遮挡背景点；构建超点共视亲和度与同帧 `cannot_link` 排斥图并聚类出物体节点 | Stage A1 产物, `FramePacket`, `BaseOpenVocabSegmenter` | Stage A3 | 彻底消除背景透射与半边物体截断；相邻不同实例（如 desk 与 monitor/chair）不粘连 |
| [stage3_node_enrichment.py](../semantic_map/offline/stage3_node_enrichment.py) | `ObjectNodeEnricher` | 按覆盖率/中心度/非截断/视角夹角多样性选 Top-K 视角，保存紧致图与高亮上下文图，融合 CLIP+DINOv2 向量并调用 VLM 生成属性卡片 | Stage A2 物体节点, `frame_map`, `BaseFeatureExtractor`, 可选 `VLMClient` | Stage A4, Stage A5 | 每个物体节点产出 `views/obj_*/` 归档图、多模态向量与结构化 JSON 属性描述 |
| [stage4_scene_graph.py](../semantic_map/offline/stage4_scene_graph.py) | `SceneGraphBuilder` | 自由空间距离变换断开窄门洞切分房间并推理房间类型；阶段一 3D 几何规则判定 5 类空间关系，阶段二在共视关键帧绘制 `[1]/[2]` SoM 标注图并支持 VLM 复核 | Stage A1 平面, Stage A3 富化节点, `frame_map`, 可选 `VLMClient` | Stage A5, `eval/` | 正确切分多房间拓扑，输出 `scene_graph.json`、`node_embeddings.npz` 与 `som_relations/` 共视图 |
| [stage5_retriever.py](../semantic_map/offline/stage5_retriever.py) | `MultimodalSceneGraphRetriever`, `parse_spatial_referring_query` | 四模式混合检索：开放词汇文本、以图搜物（CLIP+DINOv2）、空间指代子图匹配、跨房间+功能意图检索 | `SceneGraph`, `BaseFeatureExtractor` | CLI 查询、ROS2、评测器 | 复杂指代查询（如 `"the monitor on top of the desk"`）Top-1 精确命中目标实例并附带推理路径 |
| [pipeline.py](../semantic_map/offline/pipeline.py) | `OfflineSceneGraphPipeline` | 编排 Stage A1–A5，自动读写阶段缓存支持 `--from-stage/--to-stage` 续跑，输出耗时与数量统计 `pipeline_summary.json` | 全部 Stage A1–A5 与 `datasets/` | `scripts/run_offline_pipeline.py` | 任意阶段独立可重跑，全链路状态可观测 |

### 2.4 量化评测与 CLI / 测试层

| 文件路径 | 实现功能 | 预期输出 |
| :--- | :--- | :--- |
| [metrics_3d.py](../semantic_map/eval/metrics_3d.py) | 计算 3D `mIoU`、`mAcc`、`AP@25`、`AP@50`、**实例粘连率（`merge_rate`）**与**实例分裂率（`split_rate`）** | 标准评测字典，供路线 A 与路线 B 横向对比 |
| [metrics_scene_graph.py](../semantic_map/eval/metrics_scene_graph.py) | 计算 3D AABB IoU、空间关系边 `Precision/Recall/F1`（3DSSG）与指代检索 `Acc@25/50`、`Recall@1/5`（ScanRefer/Nr3D） | 路线 A 场景图与多模态检索定量成绩单 |
| [run_offline_pipeline.py](../scripts/run_offline_pipeline.py) | 一键启动完整流水线、合成冒烟测试、断点续跑与即时查询 CLI | 产出目录产物 + `pipeline_summary.json` |
| [eval_offline_scene_graph.py](../scripts/eval_offline_scene_graph.py) | 自动化加载已建 `scene_graph.json` 与数据集真值输出定量评测 JSON | 评测汇总 JSON |
| [test_track_a_pipeline.py](../tests/test_track_a_pipeline.py) | 覆盖 Stage A1–A5 单测、Z-Buffer 遮挡校验、断点续跑与全链路集成测试 | 无 GPU 纯 CPU 全部通过 |

---

## 三、 里程碑开发节奏与各阶段验收标准（M0 → M5）

| 里程碑 | 核心任务与实操命令 | 推荐验证数据集与算力 | 量化验收目标 |
| :---: | :--- | :--- | :--- |
| **M0：骨架闭环（已完成）** | 跑通合成场景全链路、断点续跑与全部单元测试：<br>`python3 scripts/run_offline_pipeline.py --synthetic --query "the monitor on top of the desk"`<br>`python3 scripts/eval_offline_scene_graph.py --synthetic` | 本地 Mac CPU + `SyntheticIndoorDataset` | 2 个房间、5 个独立物体、`AP@50 = 1.0`、`merge_rate = 0.0`、空间关系 `F1 = 1.0`、3 条指代查询 `Recall@1 = 1.0` |
| **M1：几何分解精调** | 单独运行 `--to-stage stage1_geometry`，在真实点云上调优法线 RANSAC 与超点参数（可选接入 Open3D / Felzenszwalb C++ 加速） | 本地 / Colab + `S3DIS` & `ScanNet (scene0000_00)` | 地面/墙体分离 IoU `> 0.90`，单场景超点数控制在 `800–3000` 个且跨物体边界泄漏率低 |
| **M2：真实 2D 感知接入与 Z-Buffer 调优** | 切换 `perception.backend: hf_grounded_sam2`（或新增 `RAM++` 自动开放词汇发现），运行 `--from-stage stage2_visibility --to-stage stage2_visibility` | Colab L4 / 4090 + `ScanNet (scene0000_00)` & `Replica` | `ScanNet20` 3D `AP@25 >= 0.45`、实例粘连率较 v1 Baseline 下降 `> 50%`；`stage2_objects.json` 缓存可复用 |
| **M3：多模态特征与 VLM 属性富化** | 切换 `feature_backend: siglip_dinov2` 并开启 `enable_vlm: true`（对接本地 `Qwen2.5-VL-7B` 或 API），从缓存续跑 `--from-stage stage3_enrichment` | 4090 / 5090 + `ScanNet` & `Replica` | 每个物体节点产出 3–5 张互补视角、`node_embeddings.npz` 维度对齐且属性 JSON 解析成功率 `> 95%` |
| **M4：多房间拓扑与 SoM-VLM 关系确认** | 在 `Matterport3D` 调优 `room_erosion_radius_m` 房间切分，在 `3DSSG` 上开启 `enable_vlm_relation_verify: true` 做关系边消融 | 4090 / 5090 + `Matterport3D` & `3DSSG` | 房间切分准确匹配连通拓扑；SoM-VLM 复核后关系 `Precision` 较纯几何规则显著提升 |
| **M5：复杂多模态检索基准评测** | 接入 `ScanRefer / Nr3D` JSON 标注，扩展 LLM 子图解析器与 Top-3 候选 VLM 视觉重排，跑完 `eval_offline_scene_graph.py` | 4090 / 5090 + `ScanNet + ScanRefer/Nr3D` | 输出完整的开放词汇检索、以图搜物与复杂空间指代 `Acc@0.25 / Acc@0.50 / Recall@5` 对比表 |
