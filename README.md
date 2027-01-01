# 北斗 · 人群密度监测与踩踏预警系统

> 基于改进 YOLOv8m 与北斗定位的航拍人群密度监测与踩踏预警系统（VisDrone2019-DET）。作者：llqvpll。

## 项目简介

系统以无人机航拍图像为输入，检测画面中的行人与人群目标，按网格计算局部人群密度并分级预警，用于识别局部人群聚集带来的踩踏风险；检测结果可结合北斗定位与短报文回传地理坐标。检测模型在 YOLOv8m 基础上引入 P2 检测分支、NWD 损失、轻量化卷积与注意力模块，形成四组可复现的消融变体。系统提供 Web 工作台与桌面应用两种运行方式。

## 主要功能

- 人群密度监测与踩踏预警：网格局部密度、风险分级（关注 / 警戒 / 危险）、面积自动标定（由行人框尺寸估算 GSD，支持斜拍透视校正）、视频逐帧平滑与告警滞回。
- 小目标检测：改进 YOLOv8m 模型（v1 至 v4 四个变体），支持内置切片推理与可选 SAHI。
- 北斗定位与回传：串口、回放、模拟三种定位源，NMEA 解析，像素到经纬度映射，短报文编码，存储卡日志轨迹查询与时间对齐。
- 工程支持：FastAPI 后端与原生 JavaScript 前端（无需构建），演示模式降级，异步视频任务，Docker 部署，GitHub Actions 持续集成。

## 模型改进与消融变体

| 模块 | 说明 |
|---|---|
| P2 检测分支 | 增加 stride=4 检测头，提高小目标召回 |
| NWD 损失 | 归一化 Wasserstein 距离替代部分 IoU 项，缓解小目标位置偏差对损失的影响 |
| EMA-lite 注意力 | 坐标注意力结构的轻量实现，跨通道与空间门控 |
| DySample 上采样 | 可学习偏移的动态上采样 |
| DualConv | 双路卷积（分组卷积与点卷积并联加通道重排） |
| Slim-Neck（GSConv） | 颈部轻量化结构 |

四个消融变体见 [`src/ABLATION.md`](src/ABLATION.md)：v1 为基线（DualConv，四尺度），v2 增加 Slim-Neck，v3 剪除 P5，v4 合并两项改动（推荐）。

实测（ultralytics 8.4.148，CPU 冒烟测试）：v4 参数量 17,552,134，较 v1 减少 29.5%。

## 目录结构

```
.
├── src/                        # 训练、推理与服务端源码
│   ├── train_v8.py             # 训练入口，--variant 选择消融变体
│   ├── ABLATION.md             # 消融变体说明
│   ├── custom_loss.py          # NWD 与 DFL 损失
│   ├── custom_modules/         # 自定义模块与 ultralytics 注入工具
│   ├── *.yaml                  # 四个变体结构与 VisDrone 数据配置
│   ├── visdrone2yolo.py        # VisDrone 标注转换
│   ├── install_custom_modules.py  # 注册自定义模块到 ultralytics
│   ├── make_smoke_data.py      # 生成合成小数据集（冒烟测试）
│   ├── test_modules.py / 环境验证.py / 显卡检查.py
│   ├── KAGGLE.md / 一键运行.bat
│   ├── 首次安装.bat / 启动应用.bat
│   ├── export_model.py         # 导出 ONNX / TensorRT / OpenVINO / TorchScript
│   ├── launcher.py / build_desktop.py  # 桌面应用打包入口与 PyInstaller 打包脚本
│   ├── server/                 # FastAPI 后端：core/ routers/ schemas/ services/ static/ tests/
│   └── rust_density/           # 局部密度 Rust 动态库
├── docs/                       # 技术报告与调研文档（索引见 docs/README.md）
├── .github/workflows/ci.yml
├── LICENSE
└── .gitignore
```

## 快速开始

```bash
pip install ultralytics==8.4.148
cd src
python install_custom_modules.py     # 注册自定义模块（一次）
# 重新打开终端
python test_modules.py               # 自检
python visdrone2yolo.py --src <VisDrone2019-DET> --dst <dst> --mode copy
python train_v8.py --variant v4      # 训练（需 GPU；CPU 可加 --quick 冒烟）
```

### 桌面应用

方式一（源码运行）：首次使用双击 `src/首次安装.bat`，创建项目内 `.venv` 并安装 `server/requirements.txt`；之后双击 `src/启动应用.bat`，后端以内置服务启动并在原生窗口（WebView2，pywebview）中打开。未安装 pywebview 时回退为 Edge/Chrome 应用窗口。

方式二（独立 exe）：在 `src` 下执行 `python build_desktop.py --mode full`，生成 `%LOCALAPPDATA%/Programs/BDS-YOLO/BDS-YOLO.exe`。双击即可运行，不依赖 Python 环境与浏览器；运行输出与日志位于 `%LOCALAPPDATA%/BDS-YOLO/`。

也可在浏览器打开后安装为 PWA 应用。

无 GPU 时可先生成合成数据做冒烟测试：

```bash
python make_smoke_data.py
python train_v8.py --variant v4 --quick
```

完整说明、显存配置与 Kaggle 流程见 [`src/README.md`](src/README.md)。

## 许可与引用

- 本项目采用 GNU Affero General Public License v3.0（AGPL-3.0），见 [LICENSE](LICENSE)。
- 项目基于 [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)（AGPL-3.0）改进，包含对 ultralytics 的补丁工具与自定义模块；训练代码、模型权重以及发布的桌面程序与容器镜像均按 AGPL-3.0 分发。对外分发或通过网络提供服务时，需按该许可证提供对应源码。
- `custom_modules/gsconv.py` 整理自 [Slim-Neck by GSConv](https://github.com/AlanLi1997/slim-neck-by-gsconv)（GPL-3.0，与 AGPL-3.0 兼容），使用时请遵守其许可证并引用原文。
- VisDrone2019-DET 数据集版权归 VisDrone 挑战赛所有，本仓库不包含数据。

用于论文时请引用 VisDrone、YOLOv8、Slim-Neck (GSConv)、NWD、DySample、EMA 等相关工作。
