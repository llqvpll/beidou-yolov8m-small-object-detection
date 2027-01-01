# 北斗 + 改进 YOLOv8m 小目标识别辅助系统

> 面向无人机航拍（VisDrone2019-DET）场景的小目标检测改进方案，并作为北斗（BDS）高精度定位 / 短报文回传能力的前端感知模块。
> 作者：llqvpll。

## 项目简介

在无人机对地观测中，行人、车辆等目标在画面里占比极小、易被漏检。本项目在 YOLOv8m 上做了一系列面向小目标的改进，
并把它接到北斗终端上：检测出的目标框经北斗短报文回传坐标，结合北斗高精度定位实现"通、导、授、救"一体化的辅助系统。

在此基础上还内置了**人群密度与聚集预警**：网格化的局部密度（能从"整体不挤、角落挤爆"里把局部热点揪出来）、
分级告警（正常 / 关注 / 警戒 / 危险）、面积自动标定（行人框尺寸反推 GSD，斜拍画面按行做透视校正）、
北斗坐标联动与短报文回传；整套界面可**作为桌面应用**运行（PWA 安装或 `启动应用.bat` 独立窗口）。

### 模型改进点（消融可复现）

| 模块 | 作用 |
|---|---|
| EMA 注意力（EMA-lite） | 跨通道-空间注意力，强化小目标响应 |
| DySample 动态上采样 | 可学习偏移的上采样，替换 CARAFE，更轻 |
| DualConv 双路轻量卷积 | 并联 + channel shuffle，提质不暴涨参数量 |
| Slim-Neck（GSConv） | 颈部轻量化，降参数量/算力 |
| NWD 损失 | 归一化 Gaussian Wasserstein 距离，缓解小目标 IoU 不敏感 |
| P2 检测分支 | 增加大分辨率检测头，专治极小目标 |

四个消融变体见 [`修正版代码/ABLATION.md`](修正版代码/ABLATION.md)：
`v1` 基线（DualConv，4 尺度）-> `v2`（+Slim-Neck）-> `v3`（剪 P5，3 尺度）-> `v4`（两者，推荐）。

实测（ultralytics 8.4.148，CPU 冒烟）：v4 参数量 17,552,134、比 v1 少 29.5%，结构可跑通、可复现。

## 核心功能

- **小目标检测**：切片推理（内置实现，可选 SAHI）、P2 高分辨率头、低置信度候选 + 前端滑块二次过滤。
- **人群密度与聚集预警**：
  - 网格局部密度：每人按落脚点归格，Rust 加速（300 框约 25 us/帧）；
  - 峰值热点格 + 风险分级，`risk_level` 取全局 / 局部峰值中更严重者；
  - 面积自动标定：行人框尺寸反推 GSD（宽高比过滤 + 身高先验兜底）；斜拍画面按横带估算并线性拟合 mpp(y)，
    每行网格单独面积（透视校正）；
  - 视频逐帧 EMA 平滑与告警滞回（连续 N 帧越线才告警），内存有界 + 中间统计落盘。
- **北斗能力**：串口 / 回放 / 模拟三源定位，像素 -> 经纬度映射，短报文编码（区域 / 全球档降级），
  星座构成、精度档位、时间基准、存储卡轨迹对齐。
- **工程化**：FastAPI 后端 + 零依赖前端，演示模式优雅降级，任务异步 + 断点统计，
  pytest / cargo test / JS 检查三级测试与 GitHub Actions CI，多阶段 Docker 构建。

## 目录结构

```
.
├── 修正版代码/                 # 全部可运行代码 + 说明（详见其 README.md）
│   ├── train_v8.py             #   训练入口，--variant 切换消融变体
│   ├── ABLATION.md             #   4 个消融变体（v1~v4）说明与预期
│   ├── custom_loss.py          #   NWD + DFL 损失
│   ├── custom_modules/         #   自定义模块（EMA / DySample / DualConv / GSConv / 安装器）
│   ├── *.yaml                  #   4 份变体结构 + VisDrone 数据配置
│   ├── visdrone2yolo.py        #   VisDrone 官方标注 -> YOLO 格式转换（必跑一次）
│   ├── install_custom_modules.py  # 把自定义模块写入 ultralytics 源码（幂等 + 备份）
│   ├── make_smoke_data.py      #   生成合成小数据集（CPU 冒烟测试用）
│   ├── test_modules.py / 环境验证.py / 显卡检查.py  # 自检 / 排障
│   ├── KAGGLE.md / 一键运行.bat   # 云 GPU 手册 / Windows 一键训练
│   ├── 首次安装.bat / 启动应用.bat  # 首次建 .venv 装依赖 / 双击启动桌面应用
│   ├── export_model.py         # 导出 ONNX / TensorRT / OpenVINO / TorchScript
│   ├── server/                 # 推理后端（FastAPI）：core/ routers/ schemas/ services/ static/ tests/
│   └── rust_density/           # 局部人群密度 Rust 核心（人数统计之后执行；ctypes 调用）
├── docs/                       # 技术分析报告、代码优化清单与开源调研（索引见 docs/README.md）
│   ├── README.md               #   文档索引
│   ├── 技术分析_北斗YOLOv8m小目标识别辅助系统.md
│   ├── YOLOv8m改进模型_代码优化分析报告.md  # 问题分级清单（P0/P1/P2）+ 修复说明
│   ├── 改进YOLOv8m_技术分析报告.md
│   ├── 开源项目参考清单.md                 # 参考的开源项目 / 论文
│   └── RELATED_WORKS.md                   # 相关工作调研
├── .github/workflows/ci.yml    # CI：pytest / cargo test / JS 检查
├── LICENSE
└── .gitignore
```

## 快速开始

```bash
pip install ultralytics==8.4.148
cd 修正版代码
python install_custom_modules.py     # 1) 自定义模块写入 ultralytics（一次）
# 重新开一个终端
python test_modules.py               # 2) 自检
python visdrone2yolo.py --src <VisDrone2019-DET> --dst <dst> --mode copy  # 3) 转数据
python train_v8.py --variant v4      # 4) 训练（需 GPU；CPU 仅建议 --quick 冒烟）
```

### 当作桌面应用使用

首次使用先双击 `修正版代码/首次安装.bat`：自动创建项目内 `.venv` 并安装 `server/requirements.txt`（只需一次）。
之后双击 `修正版代码/启动应用.bat`：自动起后端并打开独立应用窗口（不再占用浏览器标签页）。
也可以在浏览器打开工作台后，点右下角「安装为应用」，之后从开始菜单 / 桌面图标启动（PWA）。

无 GPU 时先本地冒烟（无需数据集）：
```bash
python make_smoke_data.py
python train_v8.py --variant v4 --quick
```
完整说明、显存配置、Kaggle / 云 GPU 流程见 [`修正版代码/README.md`](修正版代码/README.md)。

## 许可与引用

- 本项目以 MIT 许可发布（见 [LICENSE](LICENSE)）。
- `custom_modules/gsconv.py` 整理自 [Slim-Neck by GSConv](https://github.com/AlanLi1997/slim-neck-by-gsconv)，请遵守其许可并在论文中引用。
- 检测基座为 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0），本仓库不 bundled 其源码。
- VisDrone2019-DET 数据集版权归 VisDrone 挑战赛方，须按其许可使用；本仓库不含数据。

如用于论文，请引用 VisDrone、YOLOv8、Slim-Neck(GSConv)、NWD、DySample、EMA 等相关工作。
