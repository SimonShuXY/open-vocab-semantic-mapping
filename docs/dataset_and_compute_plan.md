# 云盘数据集实盘核查与双路线实验 / 算力执行规划

> 本规划与仓库 `feat/offline-scene-graph` 分支配套，完整记录 Google Drive `MyDrive/datasets/` 现有数据核查结果、后续精准补充清单、Colab 与远程 4090/5090 算力分工及分阶段执行排期。

## 一、 现有云盘数据与关键预处理提醒

1. **ScanNet v2（`scannet/scans/`：`scene0000_00`, `scene0011_00`, `scene0050_00`, `scene0231_00`）**：
   - 包含完整的 `*.sens`、`*_vh_clean_2.ply`、`*_vh_clean_2.labels.ply`、`*.aggregation.json`、`*.segs.json`，以及配套的 `scannet200_mapping/`、`nr3d & Sr3D` CSV 与 `text_annotations/multi3drefer/` JSON。
   - **预处理要求**：原始图像/深度/位姿封装在 `.sens` 中，实验前需使用 [tools/unpack_scannet_sens.py](../tools/unpack_scannet_sens.py) 抽帧解包。
2. **Replica（`replica/Replica.zip`, 11.6 GB）**：含全部 8 个标准室内场景，Colab 上可按单场景解压（如 `office0`、`room0`）快速做消融验证。
3. **Matterport3D（`mp3d_extra/v1/scans/2t7WUuJeko7` ~668 MB、`ARNzJeq3xxb` + `mp3d.zip` 2.7 GB）**：单栋多房间体量极轻，可直接在 Colab 跑通跨房间层次化场景图。
4. **nuScenes（`nuscenes/v1.0-mini.tgz`, 3.9 GB）**：6 路环视相机 + 32 线稀疏单帧 LiDAR + 3D Box 真值，适合 Colab 验证路线 B 稀疏多目在线建图。
5. **S3DIS（`s3dis/Stanford3dDataset_v1.2.zip`, 4.8 GB）**：纯 3D 全局点云（无逐帧 RGB 图像），专用于 Stage A1 法线约束 RANSAC 平面与 3D Superpoints 评测。
6. **SemanticKITTI（`semantic_kitti/`）**：当前含 `velodyne.zip`（79 GB）、`labels.zip`、`poses.zip`、`calib.zip`，**缺少 `data_odometry_color.zip`（RGB 图像）**且体量超出 Colab 磁盘上限，统一留到远程 4090/5090 服务器补齐验证序列 `Sequence 08` RGB 后运行。

## 二、 后续查漏补缺优先级

- **P0（< 80 MB）**：补齐 `ScanRefer` JSON 标注与 `nuScenes-lidarseg-mini`。
- **P1（~1–2 GB / 6 GB）**：补齐 `3RScan + 3DSSG`（3–5 验证场景，评测路线 A 空间关系 F1）以及 `KITTI Seq 08` RGB 图像（仅放远程服务器）。
- **P2（按需扩容）**：使用 `download_scannet.py` 补充 6–10 个 ScanNet `val` 场景 + 2–3 个 `ScanNet++` 高清鱼眼/激光场景。

## 三、 Colab vs 远程 4090 / 5090 算力分工

- **Colab 直接出结果**：通过一键 Notebook [notebooks/colab_track_a_e2e.ipynb](../notebooks/colab_track_a_e2e.ipynb) 跑通 ScanNet 4 场景（抽帧解包 + Nr3D/Sr3D/Multi3DRefer 检索）、Replica 局部场景（`office0`, `room0`）、MP3D 单栋房屋（`2t7WUuJeko7`）、nuScenes `v1.0-mini` 与 S3DIS `Area_5` 几何评测；阶段缓存自动落盘回 Google Drive 防断连。
- **远程 4090 / 5090 服务器**：负责 `SemanticKITTI Sequence 08`（79GB 点云 + RGB）、本地大参数 VLM（`Qwen2.5-VL-7B/32B`）全量属性与 SoM-VLM 空间关系批量推理、`Replica` 全 8 场景 / `ScanNet200` / `3DSSG` / `ScanNet++` 全量 Benchmark 汇总以及独占物理卡真实 FPS 压测。
