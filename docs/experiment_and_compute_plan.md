# 公开数据集实验选型与 Colab / 远程服务器算力规划

本文档结合 `datasets/` 目录下已准备好的公开数据集体量与文件完整性，规划 **本地 Mac → Google Colab → 远程 RTX 4090/5090 服务器** 三级算力分工及数据补齐清单。

---

## 一、 现有公开数据集核查与实验分工

| 目录 | 包含文件与体量 | 状态 | 实验角色与注意事项 | 适用路线 |
| :--- | :--- | :---: | :--- | :---: |
| `datasets/replica/` | `Replica.zip` (11.6 GB) | ✅ 完整 | **最快出结果基准**：按需仅解压单个场景（如 `room0`, `office0`，~1.5 GB）到高速本地盘即可在 Colab 跑通 | 路线 B + 路线 A |
| `datasets/scannet/` + `scannet200_mapping/` | `scene0000_00`, `scene0011_00`, `scene0050_00`, `scene0231_00`（含 `.sens` 3.4 GB + `.aggregation.json` + `.segs.json` + `_vh_clean_2.labels.ply`）+ `scannetv2-labels.combined.tsv` + `scannet200` 映射脚本 | ⚠️ 需先抽帧解包 `.sens` | **核心主力实验集**：先运行 [tools/unpack_scannet_sens.py](../tools/unpack_scannet_sens.py) 抽帧解包，即可利用 `.aggregation.json + .segs.json` 计算真实 3D 实例 `AP@25 / AP@50 / Merge Rate` | 路线 B + 路线 A |
| `datasets/nr3d & Sr3D/` + `text_annotations/` | `nr3d.csv`, `sr3d.csv`, `sr3d+.csv`, `sr3d_train/test.csv`, `multi3drefer/` | ✅ 完整 | **路线 A 指代与多模态检索真值**：直接挂载在已有 4 个 ScanNet 场景上 | 路线 A |
| `datasets/nuscenes/` | `v1.0-mini.tgz` (3.9 GB) | ✅ 完整 | **路线 B 稀疏单帧 LiDAR 首选**：体积轻量，6 路 RGB + 32 线 LiDAR 齐全，Colab 可直接跑 | 路线 B |
| `datasets/mp3d.zip` + `mp3d_extra/v1/scans/` | `mp3d.zip` (2.7 GB) + 建筑 `2t7WUuJeko7`, `ARNzJeq3xxb` | ✅ 完整 | **路线 A 多房间层次化场景图主集**：用于验证房间切分与跨房间检索 | 路线 A |
| `datasets/semantic_kitti/` | `velodyne` (79 GB) + `labels` (171 MB) + `calib` + `poses` | ❌ 缺 `data_odometry_color.zip` | **暂缓至远程服务器**：缺少彩色图像包 `image_2/` 且体量超 Colab 上限；建议后期仅补单序列（如 `seq 08`）彩色图在远程服务器压测 | 路线 B（后期） |
| `datasets/s3dis/` | `Stanford3dDataset_v1.2.zip` (4.8 GB) | ⚠️ 无逐帧 RGB | 仅适用于路线 A 阶段 A1 纯几何平面/超点测试，时间紧可跳过 | 路线 A（仅几何） |

---

## 二、 后续需补充的数据项清单（按优先级）

1. **P0（已通过代码解决）**：[tools/unpack_scannet_sens.py](../tools/unpack_scannet_sens.py) 流式 `.sens` 抽帧解包 + [semantic_map/datasets/scannet.py](../semantic_map/datasets/scannet.py) 真实 3D 实例 GT 与目标类别空间对齐。
2. **P0（核验项）**：确认 `Replica.zip` 内是否自带 `mesh_semantic.ply` / `info_semantic.json`；若仅为 NICE-SLAM RGB-D 渲染包，按需补充对应场景的语义网格文件。
3. **P1（路线 A 关键补充）**：**`3RScan + 3DSSG`**（10–20 个验证场景，~3–6 GB），用于给路线 A 的物体空间关系判定出具权威 `Precision / Recall / F1`。
4. **P1（路线 B 按需补充）**：KITTI Odometry 单个验证序列（如 `seq 08`）的 `image_2/` 彩色图像（~3–6 GB，避免搬运全量 65 GB）。
5. **P2（加分扩展）**：`ScanNet++`（2–3 个带 DSLR 鱼眼 + Faro 激光全局图的场景）、`nuScenes-lidarseg` 轻量逐点标签、`ScanRefer` JSON。

---

## 三、 Google Colab vs 远程 RTX 4090 / 5090 分工矩阵

### 3.1 直接在 Google Colab 出结果的实验（配合 [colab_track_b_pipeline.ipynb](../notebooks/colab_track_b_pipeline.ipynb)）
- **路线 B — `Replica` 单场景（`room0`, `office0`）**：局部解压至 `/content/data/`，GPU 跑一次分割存 `.npz` 缓存至云盘，后续秒级反复调优 3D 防粘连超参。
- **路线 B — `ScanNet (scene0000_00)` 稠密 vs 32 线虚拟稀疏 LiDAR 消融**：`stride=10` 抽帧解包仅占 < 2 GB，15–20 分钟即可输出真实 3D `mIoU / AP@50 / Merge Rate / Split Rate`。
- **路线 B — `nuScenes v1.0-mini` (3.9 GB)**：真实 32 线单帧稀疏 LiDAR + 动态目标 Raycasting 清理验证。
- **路线 A — `ScanNet (scene0000_00)` 单场景原型**：配合 `Nr3D / Sr3D / Multi3DRefer` 筛选子集，直接跑通场景图与首版检索指标。

### 3.2 必须在远程服务器（RTX 4090 / 5090）执行的重型实验
- **全量批量消融与 `ScanNet200` 长尾评测**：4 个 ScanNet 场景（20/200 类）+ 8 个 Replica 场景无人值守批跑。
- **`Matterport3D` 多房间场景图 + `3DSSG` 全量空间关系评测**：高并发调用本地 `Qwen2.5-VL-7B`（4090）/ `Qwen2.5-VL-32B AWQ`（5090）与 `SAM 2.1-Large / DINOv2-Large`（注意 5090 需 PyTorch ≥ 2.7 + CUDA 12.8 与免 C++ 编译后端）。
- **`SemanticKITTI` 长序列稀疏 LiDAR 压测**：79 GB Velodyne + 补齐 Color 需大 NVMe 与 64 GB+ 系统内存，配合 `pypatchworkpp` 验证坡道与动态清理。
- **`ScanNet++` 4K 高清鱼眼迁移 + Ubuntu ROS2 实车联调闭环**。
