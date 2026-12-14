# 三维开放词汇语义建图下一步双路线优化技术方案（v2 演进规划）

> **版本隔离说明**：本项目实习期原始规范化代码已完整冻结在标签 `v1.0.0-internship-baseline` 与归档分支 `archive/v1-internship-baseline`。后续所有 v2 开发均基于独立特性分支推进，与原始存档严格隔离，随时可通过 `git checkout v1.0.0-internship-baseline` 复现基线版本。

本方案面向**主流公开数据集可复现、可量化评测**以及**双线并行分支开发**的目标，将下一阶段升级拆分为两条职责清晰、共享感知与数据底座的技术路线：

- **路线 A（离线全局点云）**：追求**语义复杂度与多模态检索能力上限**——构建包含“楼层—房间—物体”层次结构、物体富属性节点、几何 + VLM 双重确认空间关系边及多模态嵌入向量的 3D 场景图（3D Scene Graph）。
- **路线 B（在线单帧点云）**：严格**脱离全局点云依赖**，追求**增量建图稳定性、语义准确率与低实例粘连率**——基于双层对象中心地图（稀疏背景体素 + 独立实例对象池）、单帧几何净化与共视排斥关联，输出高精度三维语义与实例地图。

---

## 一、 总体双轨架构与主流公开数据集验证体系

### 1.1 双路线系统数据流

```mermaid
flowchart TD
    subgraph Datasets["统一公开数据集适配层 (semantic_map/datasets)"]
        DS_SN["ScanNet v2 + ScanNet200 + ScanRefer/Nr3D (双路线主力)"]
        DS_REP["Replica (轻量化标准消融基准)"]
        DS_SPP["ScanNet++ (高清 RGB-D + 鱼眼 + 激光全局图)"]
        DS_MP["Matterport3D / HM3D-Sem (多房间层次真值)"]
        DS_SG["3RScan + 3DSSG (物体空间关系边金标准)"]
        DS_LI["nuScenes v1.0-mini + SemanticKITTI (稀疏单帧 LiDAR + 动态场景)"]
        DS_S3["S3DIS (纯 3D 全局点云，用于几何分解模块验证)"]
        ADAPTER["Unified DatasetAdapter (+ 室内虚拟稀疏 LiDAR 采样器)"]
    end

    subgraph Shared["共享基础能力层 (feat/shared-datasets-eval)"]
        SEG["2D 开放词汇实例分割 (免 CUDA 编译后端: HF GroundingDINO / YOLO-World + SAM 2 / MobileSAM)"]
        EVAL["统一量化评测套件 (3D mIoU / AP@25 / AP@50 / 粘连率 / Relation F1 / Retrieval R@K)"]
    end

    subgraph TrackA["路线 A：离线全局点云深度语义建图 (feat/offline-scene-graph)"]
        A1["全局几何分解 (法线约束分块 RANSAC 平面 + 3D Superpoints)"]
        A2["Z-Buffer 精确可见性投影 + 2D-3D 多视角实例聚类"]
        A3["物体节点富化 (Top-K 多视角 CLIP/DINOv2 + VLM 属性卡片)"]
        A4["房间切分 + 几何候选与 SoM-VLM 空间关系确认"]
        A5["层次化 3D 场景图与混合多模态检索引擎"]
    end

    subgraph TrackB["路线 B：在线单帧点云增量精准建图 (feat/online-single-frame)"]
        B1["单帧前置地面剥离 + 掩码腐蚀与深度 MAD 飞点滤除"]
        B2["单帧 3D 实例观测生成 (严格不访问全局点云)"]
        B3["多线索匈牙利关联 + 2D 共视排斥防粘连门控"]
        B4["双层地图更新 (稀疏背景体素 Raycasting + 独立实例对象池)"]
        B5["加权贝叶斯语义更新 + 三态生命周期管理"]
        B6["导出高精度语义/实例点云与 objectInfo.json"]
    end

    DS_SN --> ADAPTER
    DS_REP --> ADAPTER
    DS_SPP --> ADAPTER
    DS_MP --> ADAPTER
    DS_SG --> ADAPTER
    DS_LI --> ADAPTER
    DS_S3 --> A1

    ADAPTER -->|"全局点云 + 全量 RGB 帧 + 位姿"| TrackA
    ADAPTER -->|"严格流式输入: 单帧 RGB + 单帧点云 + 当前位姿"| TrackB
    SEG --> A2
    SEG --> B1

    A1 --> A2 --> A3 --> A4 --> A5
    B1 --> B2 --> B3 --> B4 --> B5 --> B6

    A5 --> EVAL
    B6 --> EVAL
```

### 1.2 主流公开数据集分层分工矩阵（结合已有资源与增量补充）

按当前 3D 开放词汇建图、3D 场景图与机器人导航领域的主流评测标准，将数据集划分为三个核心梯队并标注准备状态：

#### 第一梯队：室内开放词汇 3D 语义与实例建图核心基准（双路线必跑）

| 数据集 | 准备状态 | 核心输入与真值特点 | 验证定位 | 适用路线 |
| :--- | :---: | :--- | :--- | :---: |
| **ScanNet v2**（含 **ScanNet200** 映射） | ✅ 已有 | 逐帧 RGB + 深度图（反投影单帧点云）+ 位姿 + 全局重建点云 `*_vh_clean_2.ply` + 20 类 / 200 类长尾 3D 语义与实例真值 | **双路线核心主力基准**：同场景直接横向对比路线 A vs 路线 B；利用 ScanNet200 检验长尾细粒度开放词汇识别能力 | 路线 A + 路线 B |
| **Replica**（`room0–2`, `office0–4`） | 🔜 优先补充 | 8 个高保真无噪声室内合成场景，含完美位姿、RGB-D 序列与全局 Mesh/点云 | **Colab 快速消融与论文同口径对比基准**：体量小、零位姿漂移，与 ConceptGraphs / HOV-SG / BBQ 直接对齐，重点调试路线 B 防粘连 | 路线 A + 路线 B |
| **ScanNet++**（抽选 2–3 场景） | 🔜 进阶补充 | iPhone RGB-D 流 + **DSLR 鱼眼相机图像** + **Faro 激光雷达全局点云** + 千级细粒度标注 | **真机传感器迁移验证基准**：与四轮足机器人（双鱼眼 + LiDAR）硬件形态高度一致，重点验证鱼眼模型投影与细粒度分割 | 路线 A + 路线 B |

#### 第二梯队：3D 场景图（房间层次 + 空间关系）与多模态检索基准（路线 A 专项）

| 数据集 | 准备状态 | 核心输入与真值特点 | 验证定位 | 适用路线 |
| :--- | :---: | :--- | :--- | :---: |
| **ScanRefer / ReferIt3D (Nr3D, Sr3D) / Multi3DRefer** | 🔜 轻量补充（几十 MB JSON） | 直接挂载在现有 **ScanNet v2** 之上，提供数万条包含复杂空间关系的自然语言指代标注 | **多模态与复杂空间指代检索主基准**：零额外点云下载，直接量化评测 `Acc@0.25 / Acc@0.50` 与 `Recall@K` | 路线 A |
| **Matterport3D (MP3D)**（后续可扩展 **HM3D-Sem**） | ✅ 已有 MP3D | 多房间/多楼层真实室内扫描、多视角 RGB-D、全局网格与**房间区域/功能语义真值** | **跨房间层次化场景图主基准**：专门验证房间切分、门洞可通行边界、房间功能推理及跨房间检索 | 路线 A |
| **3RScan + 3DSSG** | 🔜 建议补充 | 真实室内 RGB-D 扫描 + 大规模人工标注的**物体属性与成对空间/语义关系边**（`supported_by`, `standing_on`, `next_to`, `attached_to` 等） | **3D 空间关系判定“金标准”**：专门用于定量评测路线 A 两阶段（几何 + SoM-VLM）关系确认的 `Precision / Recall / F1` | 路线 A |
| **S3DIS**（`Stanford3dDataset_v1.2`） | ✅ 已有 | 按 Area/Room 组织的彩色 3D 全局点云与实例标注（原包**不含**逐帧 RGB 相机流） | **路线 A 阶段 A1 纯几何模块单元测试集**：专门验证法线约束 RANSAC 地面/墙体分离与 3D Superpoints 边界质量 | 路线 A（纯几何模块） |

#### 第三梯队：稀疏单帧激光雷达与动态环境压测基准（路线 B 稀疏点云专项）

| 数据集 | 准备状态 | 核心输入与真值特点 | 验证定位 | 适用路线 |
| :--- | :---: | :--- | :--- | :---: |
| **nuScenes v1.0-mini** | ✅ 已有 | 6 路环视 RGB 相机 + 32 线单帧稀疏 LiDAR + 精确外参 + 3D 实例包围盒与全景/语义标注 | **多目 + 稀疏单帧 LiDAR 核心基准**：最贴近多侧相机 + 激光雷达真机形态，重点检验稀疏点云防飞点、多相机关联与动态目标清理 | 路线 B |
| **SemanticKITTI** | ✅ 已有 | 前视 RGB + 64 线单帧稀疏 LiDAR 扫描 + 精确里程计位姿 + 逐点 3D 语义与实例真值 | **室外长距离单帧激光压测基准**：重点验证单帧 Patchwork++ 坡道/路沿地面剥离、Raycasting 动态残影清除与大尺度稳定性 | 路线 B |
| **室内虚拟稀疏 LiDAR 模式**（`SparseLiDARSimulator`） | 🔧 代码内建 | 对 `ScanNet / Replica` 单帧深度反投影点云按 16/32 线激光束规律进行虚拟稀疏采样 | **室内稀疏单帧补齐方案**：既保留室内精准语义与实例真值，又能模拟真实机器人室内稀疏激光单帧条件下的抗飞点与防粘连效果 | 路线 B |

> *说明：`EuRoC` 为灰阶双目 + IMU 的纯 VIO/SLAM 定位基准，不含彩色 RGB 语义与实例标注，不纳入本阶段语义建图验证体系。*

### 1.3 统一数据契约（确保路线 B 物理隔离全局点云）

在 `semantic_map/datasets/base.py` 中定义统一数据接口，所有数据集适配器实现相同协议：

```python
@dataclass
class FramePacket:
    frame_id: int
    timestamp: float
    rgb: np.ndarray                      # (H, W, 3) uint8 RGB 图像
    local_points: Optional[np.ndarray]   # (M, 3) 传感器系单帧局部点云（深度反投影、虚拟稀疏采样或单帧 LiDAR）
    local_colors: Optional[np.ndarray]   # (M, 3) 可选 RGB 颜色
    pose_world_sensor: np.ndarray        # (4, 4) T_{world <- sensor}
    intrinsics: CameraIntrinsics         # 针孔或鱼眼内参与畸变参数
    extrinsic_sensor_cam: Optional[np.ndarray] = None  # (4, 4) T_{cam <- sensor}（LiDAR-相机外参）
    side: str = "left"

@dataclass
class GlobalScenePacket:
    global_points: np.ndarray            # (N, 3) 全局点云（仅路线 A 与评测器可读取）
    global_colors: Optional[np.ndarray]  # (N, 3)
    global_normals: Optional[np.ndarray] # (N, 3)
    gt_semantic_labels: Optional[np.ndarray] = None
    gt_instance_labels: Optional[np.ndarray] = None
    gt_room_labels: Optional[np.ndarray] = None
    gt_relations: Optional[List[Dict[str, object]]] = None  # 3DSSG 关系真值（可选）
```

- **单帧点云获取统一规则**：
  - `ScanNet v2` / `Replica` / `Matterport3D` / `ScanNet++`：由当前帧深度图反投影生成传感器系局部点云，并支持开启 `SparseLiDARSimulator`（模拟 16/32 线稀疏扫描）对路线 B 做消融压测；
  - `nuScenes v1.0-mini` / `SemanticKITTI`：直接读取单帧 LiDAR 点云 `.bin` 文件，并通过标定外参 `extrinsic_sensor_cam` 与相机对齐。

---

## 二、 路线 A：离线全局点云深度语义建图与层次化 3D 场景图方案

离线方案不追求毫秒级延迟，目标是充分利用**全局几何完整性 + 全时序多视角观测 + 视觉语言模型推理**，替代现有 [map_builder.py](../semantic_map/mapping/map_builder.py) 的简单类别投票与扁平实例列表，产出具备强多模态检索能力的 **Hierarchical 3D Scene Graph**。

### 2.1 五阶段技术流水线

#### 阶段 A1：全局几何结构分解与 3D 超点生成
1. **结构平面分离**：
   - 使用**法向量约束分块 RANSAC**（或离线 **CSF 布料模拟滤波**）分离地面与天花板，替代当前固定高度阈值 `z <= -0.6`；
   - 对非地面点执行多平面 RANSAC（法线水平，$|n_z| < 0.2$）提取主墙体平面集合 $\mathcal{W} = \{W_1, \dots, W_m\}$，记录墙体法线与边界，用于房间切分及 `against_wall` / `hanging_on` 关系判定。
2. **3D 几何超点过分割（Superpoints）**：
   - 对前景全局点云基于空间邻接、法线夹角与颜色梯度执行图分割（Felzenszwalb Graph-Based Superpoint Segmentation 或区域生长），将百万散点聚合为边界贴合物体曲面的 3D 超点 $\{SP_1, \dots, SP_S\}$。
   - **收益**：后续 2D 语义掩码向 3D 聚合时以超点为原子单元，从根本上消除跨物体边缘的语义毛刺，并可在 **S3DIS** 上独立完成几何边界质量验证。

#### 阶段 A2：无透射可见性投影与开放词汇物体节点判定
1. **Z-Buffer Splatting 遮挡剔除（替代 `depth > mean_d`）**：
   - 解决现有稀疏点云投影“背景穿透前景”且均值深度截断切掉半边物体的问题：将视锥体内全局点云按距离自适应半径（$r \propto f \cdot s_{\text{voxel}} / z$）渲染为保守深度缓冲图 $D_{\text{buf}}(u, v)$，仅对满足 $z \le D_{\text{buf}}(u, v) + \delta$（$\delta \approx 0.08\text{m}$）的前景可见点赋予当前帧 2D 掩码观测。
2. **多视角共视亲和度聚类判定物体节点（Object Node Determination）**：
   - 每帧运行开放词汇检测引导 + 像素级分割（`RAM++` 自动打标或去粘连 `GroundingDINO` + `SAM 2`），保留**独立 2D 实例掩码列表**。
   - 在 3D 超点图上统计多视角共视亲和度：若两超点在多帧共同落入**同一 2D 实例掩码**则增强亲和边，若被不同 2D 实例掩码切开则施加排斥惩罚；经层次图聚类输出精确的 3D 物体节点集合 $\mathcal{O} = \{O_1, \dots, O_M\}$，在 **ScanNet200 / Replica / ScanNet++** 上兼顾长尾物体召回与紧邻同类别多实例切分。

#### 阶段 A3：多视角优选与物体节点多模态富信息表征
在现有 [instance_extractor.py](../semantic_map/mapping/instance_extractor.py) Top-K 视角筛选基础上全面升级：
1. **质量 + 视角多样性 Top-K 选帧**：在 `coverage` 与 `centerness` 之外加入**非边缘截断惩罚**与**观测夹角分散度**，为每个物体保存 $K = 3 \sim 5$ 张互补视角（特写裁剪图 + 带周边上下文宽视野图）。
2. **多模态视觉特征向量聚合**：对 Top-K 视角提取 **SigLIP / CLIP 视觉特征**（语义对齐）与 **DINOv2 特征**（细粒度实例外观对齐），按观测质量加权融合并 L2 归一化。
3. **VLM 结构化属性卡片**：将特写图与标注了目标框的上下文图输入 VLM（如 `Qwen2.5-VL-7B/32B`），生成结构化属性字段：
   - `category`、`synonyms`、`color`、`material`、`state`（开/关/空/满）、`affordance`（功能用途，如“灭火”、“办公坐具”、“可放置饮品”）与 `detailed_caption`。

#### 阶段 A4：房间切分与“几何 + SoM-VLM”双重空间关系确认
1. **房间节点构建（在 Matterport3D 上重点验证）**：
   - 将地面与墙体投影至 2D 占据栅格，结合自由空间距离变换分水岭（Morphological Watershed / Voronoi）、墙体缺口及视觉 `door` 节点切分独立房间区域 $\mathcal{R} = \{R_1, \dots, R_P\}$；
   - 汇总房间内标志物清单与房间广角代表帧，由 VLM 推理房间类型（`office`、`meeting_room`、`corridor`、`kitchen`、`bedroom`）并建立 `Floor -> Room -> Object` 从属拓扑。
2. **两阶段空间关系确认（在 3DSSG 上量化验证）**：
   - **阶段一：3D 几何规则快速筛选候选边与硬关系**
     - `on_top_of / supported_by`：$|z_{\min}^A - z_{\max}^B| < 0.08\text{m}$ 且 XY 水平重叠率 $\text{Area}(A_{xy} \cap B_{xy}) / \text{Area}(A_{xy}) > 0.5$；
     - `inside`：物体 $A$ 点云落入物体 $B$ 的 3D OBB 比例 $> 0.7$；
     - `next_to / near`：两物体 3D 表面最近距离 $d_{\text{surf}}(A, B) < 0.8\text{m}$；
     - `against_wall / hanging_on`：与墙体平面垂直距离 $< 0.15\text{m}$；
     - `under`：物体 $A$ 位于物体 $B$ 正下方且水平投影重叠 $> 0.3$。
   - **阶段二：共视关键帧 + Set-of-Mark (SoM) VLM 复核**
     - 对几何近邻对 $(O_i, O_j)$ 检索同时清晰包含两者的最佳共视帧，在图像上叠绘带编号 `[1]`、`[2]` 的彩色轮廓；
     - 由 VLM 核验关系是否成立（剔除隔墙/隔板假边），并补充细粒度语义关系（`facing`、`tucked_under`、`between`、`part_of`），记录证据帧 ID 与置信度。

#### 阶段 A5：面向多模态检索的标准化产物与混合检索引擎
输出标准化检索包：`scene_graph.json` + `node_embeddings.npz` + `semantic_instance.ply` + `views/`，并在 **ScanRefer / Nr3D / Multi3DRefer** 上评测四类检索模式：

| 检索类型 | 示例查询 | 执行机制 |
| :--- | :--- | :--- |
| **开放词汇属性检索** | `"red fire box"` / `"黑色带轮子的办公椅"` | 融合 $\alpha \cos(E_{\text{text}}, f_{\text{clip\_vis}}) + (1-\alpha)\cos(E_{\text{text}}, f_{\text{caption}})$ 混合打分 |
| **以图搜物（Image-to-3D）** | 上传一张目标物体照片 | 计算查询图 CLIP + DINOv2 嵌入，与物体节点 Top-K 视觉特征库匹配 |
| **复杂空间指代检索** | `"靠近窗户的木桌上的显示器"` | LLM 将指令解析为查询子图 `(monitor, on_top_of, desk) + (desk, near, window)` → 场景图子图匹配 → Top-3 候选由 VLM 复核归档视角裁决 |
| **跨房间/功能意图检索** | `"去会议室找能放水杯的地方"` | 先检索房间节点 `meeting_room`，再在房内按物体 `affordance` 向量排序 |

---

## 三、 路线 B：在线单帧点云增量式高精度语义建图方案

**核心硬约束**：全程**禁止访问或调用全局点云**，仅接收单帧流 `(RGB_t, LocalPointCloud_t, Pose_t)`。核心设计围绕**建图稳定性、语义准确率与极低实例粘连率**展开。

### 3.1 六阶段在线抗粘连增量建图流水线

#### 阶段 B1：低延迟、无标签粘连的 2D 实例分割前端
1. **根治标签粘连与加速**：
   - **实时首选**：`YOLO-World v2`（预设类别文本离线重参数化，天然输出独立 `class_id`，零标签粘连）+ `MobileSAM / EdgeSAM`（或一体化 `YOLOE`）；
   - **GroundingDINO 兼容升级**：改为按 `.` 分隔符切分各类别 Token 区间后取 `argmax` + 跨类别 NMS（IoU=0.5）+ FP16 半精度推理，彻底消除 `'cabinet desk'` 粘连短语。
2. **输出独立 2D 实例掩码列表（防粘连第一道防线）**：
   - 每帧输出独立掩码三元组列表 $\{(m_t^{(k)}, c_t^{(k)}, s_t^{(k)})\}$，绝不把同类别不同物体合并为单一语义灰度值；结合 **SAM 2 记忆跟踪**或光流/重投影掩码先验平滑帧间抖动。

#### 阶段 B2：单帧局部点云前置几何净化（切断单帧粘连与边缘飞点）
对当前帧传感器坐标系点云 $P_t$ 执行四步高速净化（同时适配稠密 RGB-D 反投影与稀疏 LiDAR 单帧扫描）：
1. **有效感知距与视角裁剪**：保留可靠测距区间（室内 RGB-D 取 $0.3\text{m}\sim 4.5\text{m}$，室外/大空间 LiDAR 取 $0.4\text{m}\sim 15.0\text{m}$）；
2. **单帧前置地面剥离**：使用单帧**法向量约束 RANSAC**（室内 ScanNet / Replica）或 **Patchwork++**（室外 SemanticKITTI / nuScenes 坡道与路沿），将地面点直接分流至背景通道，**从物理上切断物体通过地面产生的连通粘连**；
3. **前景掩码自适应腐蚀 + MAD 深度主峰过滤**：
   - 对 2D 实例掩码向内腐蚀 $2\sim 4$ 像素（稀疏 LiDAR 场景按投影点密度自适应减小腐蚀半径为 $1\sim 2$ 像素）；
   - 对落入掩码的单帧非地面点计算深度中位数 $d_{\text{med}}$ 与中位数绝对偏差 $\text{MAD} = \operatorname{median}(|d_i - d_{\text{med}}|)$，仅保留 $|d_i - d_{\text{med}}| \le \max(2.5 \cdot \text{MAD}, \delta_{\min})$ 的核心点，剔除边缘背景飞点拖尾；
4. **局部欧式主簇保留**：保留最大空间连通簇作为干净的单帧 3D 实例观测 $O_t^{(k)}$，同步提取轻量视觉特征 $f_t^{(k)}$（MobileCLIP）与图像边缘截断标志。

#### 阶段 B3：双层对象中心地图表示（Object-Centric Dual-Layer Map）
抛弃“所有点混入一张点云最后统一 DBSCAN”的旧架构，在内存中解耦维护两个图层：
1. **底层：稀疏空间哈希背景体素图（室内 `3cm~5cm`，室外 `10cm`）**
   - 仅存储地面、墙面/建筑结构与占据概率（Log-Odds Occupancy）；
   - 每帧沿传感器光心至测量点执行快速 **3D DDA Raycasting 自由空间雕刻**：在 `nuScenes` 与 `SemanticKITTI` 上可实时清除移动行人、车辆留下的动态点云残影。
2. **上层：独立 3D 实例对象池（Incremental Instance Registry）**
   - 每个前景实例独立存储为 `InstanceNode`：独立局部稀疏体素表（`2~3cm` 下采样保密度均匀且控内存）、类别加权后验概率向量 $P(c)$、增量 3D OBB/AABB、滑动视觉特征 $\bar{f}^{(j)}$、Top-3 代表视角缓存、**共视排斥黑名单 `cannot_link_ids`** 与三态生命周期状态。
   - **本质优势**：相邻仅相距数厘米的两把椅子归属不同对象槽位，点云与包围盒永不发生隐式粘连。

#### 阶段 B4：多线索跨帧关联与三重防粘连护栏
将当前帧单帧观测 $\{O_t^{(k)}\}$ 与视锥体裁剪后的历史活跃实例 $\{M_{t-1}^{(j)}\}$ 构建综合相似度矩阵并用**匈牙利算法**一对一匹配：
$$S(k, j) = \lambda_{\text{geo}} \cdot \operatorname{VoxelOverlap}(O_t^{(k)}, M^{(j)}) + \lambda_{\text{vis}} \cdot \cos(f_t^{(k)}, \bar{f}^{(j)}) + \lambda_{\text{sem}} \cdot P_j(c_t^{(k)})$$
其中 $\operatorname{VoxelOverlap}$ 计算体素级近邻重合比例（而非粗糙的 AABB 重叠），并辅以**三重防粘连机制**：
1. **2D 共视排斥约束（Co-Visibility Cannot-Link）**：同一帧图像中被 2D 实例分割明确区分为两个不重叠掩码的观测，匹配到历史实例 $M_a, M_b$ 后双向写入 `cannot_link_ids`，禁止后续任何融合整理将其错误合并；
2. **合并体积暴增门控**：若某完整观测并入历史实例会导致 OBB 体积异常突增（如超过原体积 `1.8x`），则拒绝合并并新建独立实例；
3. **周期性碎片整理与异常双峰拆分**：每间隔 $N$ 帧，仅对**不存在 `cannot_link` 约束**且体素高度重合的破碎同物实例做合并（消除因短暂遮挡引起的过分裂），同时对内部存在空间断层的实例按连通体素分量拆分。

#### 阶段 B5：加权贝叶斯语义稳定化与三态生命周期管理
1. **观测质量加权语义概率更新**：
   $$w_t^{(k)} = s_{\text{conf}} \cdot \exp(-\alpha \cdot d_t) \cdot \gamma_{\text{border}}$$
   截断视角（掩码贴近图像边界）降权至 $\gamma_{\text{border}} = 0.4$，完整近距高置信视角权重更高，彻底抑制视角切换带来的语义标签闪烁。
2. **三态生命周期过滤误检鬼影**：
   - `Tentative`（观测帧数 $< 3$）：仅留存观察，不写入正式输出；
   - `Confirmed`（在 $\ge 3$ 个具视差关键帧中稳定复现）：正式生效并可实时对外发布；
   - `Pruned`（长期未复现的瞬时误检，或经 Raycasting 证实空间已清空的动态目标）：自动回收。

#### 阶段 B6：高精度最终地图导出
对所有 `Confirmed` 实例体素做轻量级单实例 SOR 离群点清理后，与底层背景体素合并：
- 输出携带 `(x, y, z, semantic_id, instance_id)` 的高精度点云 `online_semantic_instance.ply`；
- 输出与现有 ROS2 [semantic_nav_py](../ros2_ws/src/semantic_nav_py) 完全兼容的 `objectInfo.json`。

---

## 四、 算力环境适配指南（Colab / 远程 RTX 4090 & 5090）

### 4.1 硬件算力分层与模型组合推荐

| 运行环境 | 显存规格 | 推荐感知与 VLM 配置 | 适用开发任务 |
| :--- | :---: | :--- | :--- |
| **Google Colab（T4 / L4 / A100）** | 15–40 GB | 感知：HuggingFace `GroundingDINO` 或 `YOLO-World v2` + `SAM 2 (small/base)` / `MobileSAM`<br>特征：`SigLIP-base` / `OpenCLIP ViT-B/32`<br>VLM：通过 API 调用或 `Qwen2.5-VL-7B (4-bit)` | 快速原型调试、**Replica** / **ScanNet (`scene0000_00`)** 与 **nuScenes-mini** 跑通 |
| **远程服务器 RTX 4090** | 24 GB | 感知：`SAM 2.1 (base_plus/large)` + `YOLO-World v2 / GroundingDINO` (FP16)<br>VLM：本地 `Qwen2.5-VL-7B`（vLLM / Ollama） | 路线 A / 路线 B 全量消融实验、**ScanNet200** / **Matterport3D** / **3DSSG** / **SemanticKITTI** 批量评测 |
| **远程服务器 RTX 5090** | 32 GB | 感知：全精度/BF16 `SAM 2.1-Large` + `DINOv2-Large` + `SigLIP-SO400M`<br>VLM：本地 `Qwen2.5-VL-32B (AWQ/INT4)` 或高吞吐批处理 | **ScanNet++** 高清鱼眼全量建图、大规模多房间场景图与多模态检索基准评测 |

### 4.2 关键环境避坑要点（Colab 与 5090 必看）
1. **RTX 5090（Blackwell `sm_120`）CUDA 算子兼容策略**：
   - 5090 需搭配 **PyTorch $\ge 2.7$ + CUDA 12.8**；原版 GroundingDINO 的自定义 C++ CUDA 扩展 `ms_deform_attn` 在 5090 与 Colab 上极易编译报错。
   - **工程解决方案**：v2 感知封装优先采用**纯 PyTorch 免自定义 C++ 编译后端**——即 `transformers` 官方集成的 `GroundingDinoForObjectDetection`、`ultralytics` 的 `YOLO-World / YOLOE` 以及官方 `SAM 2`（PyTorch 原生 FlashAttention/SDPA），一套依赖即可在 Mac / Colab / 4090 / 5090 零编译一键运行。
2. **远程服务器与 Colab 无头可视化（Headless Rendering）**：
   - 远程 Linux 与 Colab 无法弹出 Open3D GUI 窗口（[build_semantic_map.py](../scripts/build_semantic_map.py) 需默认开启 `--no-vis`）。
   - 统一接入 **Rerun SDK**（生成 `.rrd` 时序 3D 录屏文件，本地 Mac 直接回放逐帧在线建图过程）或 **Plotly / Open3D Offscreen Rendering** 导出交互式 HTML 与多视角快照图。
3. **数据集挂载与特征缓存**：
   - Colab 上将数据解压至高速本地临时盘 `/content/data/`（避免逐帧读取云盘小文件产生高 I/O 瓶颈）；
   - 将单帧 2D 分割掩码与 CLIP 特征缓存为轻量 `.npz`，调优后端 3D 建图与防粘连关联算法时无需重复跑大模型，单次消融迭代可缩短至秒级。

---

## 五、 量化评测体系与消融实验设计

| 评测维度 | 核心定量指标 | 对应主流基准数据集 |
| :--- | :--- | :--- |
| **3D 开放词汇语义建图精度** | 3D mIoU、mAcc、长尾类别 Recall | **ScanNet v2 (20/200)**、**Replica**、**ScanNet++**、**SemanticKITTI** |
| **3D 实例精度与抗粘连（路线 B 核心）** | 3D `AP@25`、`AP@50`、**实例粘连率（Merge Rate）**、**实例分裂率（Split Rate）** | **Replica**、**ScanNet v2**（+ 虚拟稀疏采样）、**nuScenes v1.0-mini**、**SemanticKITTI** |
| **3D 场景图房间与关系精度（路线 A 核心）** | 房间分类准确率、空间关系边 `Precision / Recall / F1` | **Matterport3D**（房间层次）、**3RScan + 3DSSG**（关系边金标准） |
| **多模态与空间指代检索（路线 A 核心）** | 指代定位 `Acc@0.25 / Acc@0.50`、`Recall@1 / Recall@5`、以图搜物 `Top-1 Acc` | **ScanRefer**、**ReferIt3D (Nr3D / Sr3D)**、**Multi3DRefer** |
| **在线稳定性与运行效率（路线 B 核心）** | 单帧耗时（ms/frame, FPS）、显存峰值、标签翻转率（Label Flip Rate）、动态残影清除率 | **Replica**、**ScanNet v2**、**nuScenes v1.0-mini**、**SemanticKITTI** |

---

## 六、 分支隔离规范与分波次开发路线

### 6.1 Git 分支与原始存档隔离规范

```text
archive/v1-internship-baseline  [永久冻结，对应标签 v1.0.0-internship-baseline，绝不合入 v2 代码]
main                            [主干：文档 + 稳定验证后的公共基础模块]
├── feat/shared-datasets-eval   [公共前置分支：datasets/ + eval/ + 免编译 2D 实例分割前端]
│     ├── (合并入 main 后并行分叉)
│     ├── feat/offline-scene-graph  [路线 A 并行分支：semantic_map/offline/ + 多模态检索]
│     └── feat/online-single-frame  [路线 B 并行分支：semantic_map/online/ + 防粘连增量建图]
```

### 6.2 按数据集准备度分波次推进计划

1. **Wave 0 — 公共底座与现有数据即刻起步（`feat/shared-datasets-eval`）**：
   - 基于云盘已有的 `ScanNet (scene0000_00)` 实现 `DatasetAdapter`、`SparseLiDARSimulator`、`metrics_mapping.py`（3D mIoU、`AP@25/50`、粘连率/分裂率）与免编译 2D 实例分割前端，随后补齐 `Matterport3D`、`nuScenes v1.0-mini`、`SemanticKITTI` 适配器；合入 `main` 作为双线并行基底。
2. **Wave 1 — 补充轻量高 ROI 基准并双线并行（`Replica` + `ScanNet200` + `ScanRefer/Nr3D`）**：
   - 下载轻量 **Replica** 与几十 MB 的 **ScanNet200 / ScanRefer / Nr3D** 标注；
   - **路线 A 分支 (`feat/offline-scene-graph`)**：在 `S3DIS` 校验几何平面与超点 → 在 `ScanNet / Replica` 打通 Z-Buffer 投影、物体节点 CLIP/DINOv2/VLM 富化并在 `ScanRefer / Nr3D` 跑通复杂多模态检索 → 在 `Matterport3D` 完成多房间层次化场景图验证；
   - **路线 B 分支 (`feat/online-single-frame`)**：在 `Replica` 与 `ScanNet`（原稠密 + 虚拟稀疏采样）上调优单帧地面剥离、MAD 飞点滤除、双层对象池与 `cannot_link` 抗粘连 → 在 `nuScenes v1.0-mini` 与 `SemanticKITTI` 验证真实稀疏单帧 LiDAR 与动态目标 Raycasting 清理。
3. **Wave 2 — 权威关系评测与真机形态闭环（`3DSSG` + `ScanNet++`）**：
   - 补充 **3RScan + 3DSSG** 对路线 A 空间关系确认出具权威 `Precision / Recall / F1` 报告；
   - 抽选 2–3 个 **ScanNet++** 场景验证高清鱼眼 + 激光雷达迁移精度，汇总形成完整双路线消融实验报告并归档至 `docs/`。
