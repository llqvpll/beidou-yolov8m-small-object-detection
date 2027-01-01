# 相关工作与开源生态调研

> 检索时间：2026-10-01
> 检索方式：GitHub Search API（`sort=stars`，关键词见下表）
> 用途：参赛技术报告与论文“相关工作”章节的素材；star 数为检索时快照，随时间变化。

## 1 检索概况

| 检索关键词 | 命中仓库数 |
|---|---|
| `VisDrone YOLO` | 231 |
| `YOLOv8 UAV detection` | 298 |
| `small object detection YOLOv8` | 118 |
| `drone aerial object detection YOLO` | 52 |

“YOLO + 无人机航拍 + 小目标”方向的公开实现较多，单纯的结构改进难以形成差异。使用 YOLOv8m（中等体量）并在 VisDrone 上训练的仓库较少，检索时仅命中两个：本项目与 `jontyroades2006-lang/Drone-Traffic-Object-Detection-and-Tracking`（YOLOv8m 加 ByteTrack，用于 VisDrone）。

## 2 分类梳理

### 2.1 VisDrone 数据集工具与训练基线

| Stars | 仓库 | 定位 | 与本项目的关系 |
|---|---|---|---|
| 84 | [dronefreak/VisDrone-dataset-python-toolkit](https://github.com/dronefreak/VisDrone-dataset-python-toolkit) | 训练、评测、视频推理与标注转换工具箱 | 同数据集与任务；定位为工具集，本项目为带北斗回传的改进模型 |
| 61 | [xuanandsix/VisDrone-yolov8](https://github.com/xuanandsix/VisDrone-yolov8) | 多种 YOLOv8 变体在 VisDrone 上的训练 | 基线性质，无结构改进与回传 |
| 47 | [adityatandon/VisDrone2YOLO](https://github.com/adityatandon/VisDrone2YOLO) | VisDrone 标注转 YOLO 格式 | 与本项目 `visdrone2yolo.py` 功能相同 |
| 11 | [SEMHAQ/YOLO11_VisDrone](https://github.com/SEMHAQ/YOLO11_VisDrone) | YOLO11 在 VisDrone 上的改进 | 较新架构，无定位回传 |
| 9 | [Qxy661/yolo-applications](https://github.com/Qxy661/yolo-applications) | VisDrone 低空检测与其他场景应用 | 多场景流程可参考 |

### 2.2 无人机空中检测系统与边缘部署

| Stars | 仓库 | 定位 | 与本项目的关系 |
|---|---|---|---|
| 402 | [monemati/PX4-ROS2-Gazebo-YOLOv8](https://github.com/monemati/PX4-ROS2-Gazebo-YOLOv8) | PX4 飞控、ROS2 与 Gazebo 仿真的空中检测系统 | 工程完整度较高；使用 GPS 与 IMU，未使用北斗 |
| 91 | [alebal123bal/khadas_yolov8n_multithread](https://github.com/alebal123bal/khadas_yolov8n_multithread) | RK3588 NPU 上 YOLOv8n 多线程推理 | 边缘部署参考；本项目未做 NPU 量化 |
| 38 | [anhuipl2010/SOD-YOLO](https://github.com/anhuipl2010/SOD-YOLO) | YOLOv8 上的小目标专用增强 | 改进思路与本项目重叠较多 |
| 17 | [MartinMohammed/object-tracking-yolo-v8-mil](https://github.com/MartinMohammed/object-tracking-yolo-v8-mil) | YOLOv8 与 MIL 跟踪器的无人机目标跟踪 | 多目标跟踪方向，可补充后处理 |

### 2.3 小目标检测通用方法

| Stars | 仓库 | 定位 | 与本项目的关系 |
|---|---|---|---|
| 556 | [Koldim2001/YOLO-Patch-Based-Inference](https://github.com/Koldim2001/YOLO-Patch-Based-Inference) | SAHI 切片推理库 | 推理侧互补；本项目为训练侧结构改进，同时内置切片推理 |
| 35 | [DmitriyKras/YOLOv8-for-small-objects](https://github.com/DmitriyKras/YOLOv8-for-small-objects) | 小目标改进论文复现 | 学术基线 |
| 32 | [zhuty2001/YOLOv8n-SMALL-OBJECTS-DETECTION](https://github.com/zhuty2001/YOLOv8n-SMALL-OBJECTS-DETECTION) | 修改 YOLOv8n 结构 | 同方向的不同模块组合 |

### 2.4 场景应用

| Stars | 仓库 | 定位 | 与本项目的关系 |
|---|---|---|---|
| 16 | [InvictusRex/Autonomous-Drone-MSAR](https://github.com/InvictusRex/Autonomous-Drone-MSAR) | 无人机海上搜救（GPS/IMU 与 Jetson、树莓派） | 应用场景与本项目“救”的定位接近，定位方案为 GPS |
| 27 | [kbhujbal/GeoIntel-satellite_military_asset_classification_CNN](https://github.com/kbhujbal/GeoIntel-satellite_military_asset_classification_CNN) | SAHI 切片处理大幅卫星图像 | 大图切片思路可参考 |

## 3 对比与项目定位

| 维度 | 典型开源项目 | 本项目 |
|---|---|---|
| 数据集 | VisDrone、通用航拍、卫星影像 | VisDrone2019-DET |
| 检测模型 | YOLOv5/8/10/11 各变体 | 改进 YOLOv8m（EMA-lite、DySample、DualConv、Slim-Neck、NWD、P2） |
| 小目标优化 | 部分项目有（如 SOD-YOLO、切片推理） | 有（结构改进、NWD 损失与内置切片推理） |
| 边缘部署与仿真 | 部分项目较完整 | 未做 NPU 量化，提供 ONNX/TensorRT 导出脚本 |
| 定位与回传闭环 | 以 GPS 定位为主，未见短报文回传 | 北斗定位加短报文回传坐标 |
| 通导授救一体化 | 无 | 有，包含定位、授时、短报文与轨迹对齐 |

在检索到的公开项目中，检测、跟踪、仿真与边缘部署方向均有较成熟的工作；将检测结果经北斗短报文回传并给出地理坐标的实现尚未见到。这是本项目与同类工作的主要区别。

## 4 可作为相关工作引用的基线

1. `monemati/PX4-ROS2-Gazebo-YOLOv8`：空中检测系统的工程参考
2. `dronefreak/VisDrone-dataset-python-toolkit`：VisDrone 训练与评测工具
3. `anhuipl2010/SOD-YOLO`：小目标 YOLO 改进的直接对照
4. `Koldim2001/YOLO-Patch-Based-Inference`：切片推理互补方案

## 5 结论

本项目的差异化在于将改进的检测模型与北斗定位、短报文回传结合，形成前端感知与定位回传的完整链路；公开开源生态中同类实现较少。模型本身的改进幅度受数据与分辨率限制，相关工作章节应同时说明检测改进与系统级集成的各自贡献。
