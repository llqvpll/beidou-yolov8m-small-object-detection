# 项目源码说明

对应文档：`../docs/YOLOv8m改进模型_代码优化分析报告.md`、`ABLATION.md`

## 目录结构

```
src/
├── train_v8.py                             # 训练入口（--variant 选择消融变体）
├── custom_loss.py                          # NWD 与 DFL 损失
├── ABLATION.md                             # 四组消融变体的说明与运行方式
├── yolov8m_visdrone_improved.yaml          # v1：DualConv，四尺度
├── yolov8m_visdrone_slimneck.yaml          # v2：Slim-Neck，四尺度
├── yolov8m_visdrone_p2_nop5.yaml           # v3：剪除 P5，三尺度
├── yolov8m_visdrone_slimneck_nop5.yaml     # v4：Slim-Neck + 剪除 P5（推荐）
├── VisDrone.yaml                           # 数据配置（nc=10，train_v8.py 默认数据源）
├── visdrone2yolo.py                        # VisDrone 标注转换为 YOLO 格式
├── install_custom_modules.py               # 将自定义模块注册到 ultralytics 源码
├── test_modules.py                         # 自检脚本（形状、损失、建模）
├── make_smoke_data.py                      # 生成合成小数据集（冒烟测试）
├── 环境自检.py                             # 检查并修复 site-packages 中损坏的包
├── 环境验证.py                             # 环境、显卡、补丁、权重、数据集一次性检查
├── 显卡检查.py                             # 显卡与 CUDA 架构检查
├── KAGGLE.md                               # Kaggle 训练操作说明
├── 一键运行.bat                            # 安装环境、下载权重、注册模块、自检、训练
├── 首次安装.bat                            # 创建项目内 .venv 并安装服务端依赖
├── 启动应用.bat                            # 启动桌面应用（优先使用 .venv）
├── export_model.py                         # 导出 ONNX / TensorRT / OpenVINO / TorchScript
├── launcher.py                             # 桌面应用打包入口（PyInstaller）
├── build_desktop.py                        # 打包独立 exe（lite / full）
├── server/                                 # FastAPI 后端：core/ routers/ schemas/ services/ static/ tests/
├── rust_density/                           # 局部人群密度 Rust 动态库
│   ├── src/lib.rs                          #   网格局部密度算法、C ABI 与单元测试
│   ├── build.py                            #   构建并复制至 server/native/
│   └── README.md                           #   算法、构建与性能说明
└── custom_modules/
    ├── __init__.py
    ├── ema_attention.py                    # EMA-lite 注意力
    ├── dysample.py                         # 可学习偏移上采样
    ├── dualconv.py                         # 双路轻量卷积
    ├── gsconv.py                           # Slim-Neck：GSConv / GSBottleneck / VoVGSCSP
    ├── installer.py                        # 源码补丁安装器（幂等、带备份）
    └── register.py                         # NWD 损失挂接与安装检查
```

其余同目录脚本按用途分组（均依赖本目录的 `VisDrone.yaml` 与 `train_v8.py`）：

| 用途 | 文件 |
|---|---|
| 训练与消融 | `连续训练_v1v4.py`、`训练_v1v4.bat`、`对比指标_v1v4.py` |
| 实验数据与配图 | `汇总实验数据.py`、`报告数据.json`、`生成论文配图.py`、`生成论文配图.bat`、`matlab/make_figures.m` |
| 显存排查 | `显存测速.py` |
| 环境自检与修复 | `环境自检.py`（配合 `环境验证.py`、`显卡检查.py`） |

## 环境准备与运行

```bash
pip install ultralytics                # 已验证版本 8.4.148（8.1.x 至 8.4.x 均可）
python install_custom_modules.py       # 1) 注册自定义模块（一次）
# 重新打开终端
python test_modules.py                 # 2) 自检：形状 / 损失 / 建模

# 3) 数据：转换为 YOLO 格式（一次）
python visdrone2yolo.py --src D:/datasets/VisDrone2019-DET --dst D:/datasets/VisDrone --mode copy

# 4) 训练：--variant 选择变体
python train_v8.py --variant v4 --name visdrone_v4
```

`一键运行.bat` 可自动完成查找 Python、安装 ultralytics、注册模块、自检并选择变体开始训练。

仅使用界面（不训练）：首次双击 `首次安装.bat`（创建 `.venv` 并安装 `server/requirements.txt`，含原生窗口库 pywebview），之后双击 `启动应用.bat` 打开原生窗口（WebView2）。未安装 pywebview 时回退为 Edge/Chrome 应用窗口。

打包为独立 exe（不依赖 Python 环境与浏览器）：

```bash
pip install pyinstaller pywebview
python build_desktop.py --mode full     # 完整版（含推理依赖，体积较大）
python build_desktop.py --mode lite     # 轻量版（不含 torch/ultralytics，演示模式）
```

输出位于 `%LOCALAPPDATA%/Programs/BDS-YOLO/BDS-YOLO.exe`；运行时输出、窗口数据与日志写入 `%LOCALAPPDATA%/BDS-YOLO/`。`full` 模式会将 `src/weights/best.pt`（或默认训练产物路径下的权重）与 `server/native` 的 Rust 动态库一并打包，无外部权重时使用内嵌权重。功能说明见 `server/README.md`。

`install_custom_modules.py` 将原文件备份为 `*.bak`，可重复执行。还原时用备份覆盖 `ultralytics/nn/tasks.py` 与 `ultralytics/nn/modules/__init__.py` 即可。

## 数据准备

`train_v8.py` 的 `--data` 默认为本目录的 `VisDrone.yaml`（绝对路径，切换工作目录不受影响），不依赖 `ultralytics/cfg/datasets/` 中的配置。修改一处即可：

```yaml
# VisDrone.yaml
path: D:/datasets/VisDrone   # VisDrone2019-DET 根目录，建议绝对路径
train: images/train
val:   images/val
test:  images/test
```

目录要求：`<path>/images/{train,val,test}/*.jpg` 与 `<path>/labels/{train,val,test}/*.txt`（YOLO 格式，同名文件）。

VisDrone 官方标注不是 YOLO 格式，每行为 8 个逗号分隔字段：

```
bbox_left, bbox_top, bbox_width, bbox_height, score, category, truncation, occlusion
```

使用 `visdrone2yolo.py` 转换：

```bash
python visdrone2yolo.py --src D:/datasets/VisDrone2019-DET --dst D:/datasets/VisDrone --mode copy
# --mode symlink 使用软链接节省磁盘；--only train 只转换一个 split
```

转换规则：丢弃 `score == 0`（忽略区域）、`category == 0`（ignored regions）与 `category == 11`（others），`category 1~10` 映射为 `0~9`，越界框先裁剪到画布内再归一化。转换后将 `VisDrone.yaml` 的 `path` 指向 `--dst`。

`--mode symlink` 在打包上传云平台时会产生失效链接，此类场景使用 `--mode copy`。

临时更换数据集：`python train_v8.py --variant v4 --data /path/to/other.yaml`。首次训练前需将 `yolov8m.pt` 放在本目录（脚本按名称加载预训练权重）。

## 无 GPU 环境

`train_v8.py` 根据 `torch.cuda.is_available()` 自适应设备：

- 有 GPU：使用 `--device 0`（默认）。
- 无 GPU 且 `--quick`：回退 `cpu`，`workers` 降至不超过 2，关闭 `amp`。
- 无 GPU 且正式训练：提示使用云 GPU 后退出（退出码 3），`一键运行.bat` 识别该退出码并跳过。
- 强制 CPU 调试：`python train_v8.py --variant v1 --force-cpu`。

本地冒烟测试（无需数据集与 GPU）：

```bash
python make_smoke_data.py          # 生成合成数据集（24 训练 / 8 验证，10 类）
python train_v8.py --variant v4 --quick
```

`--quick` 使用 `冒烟测试数据集/smoke.yaml`，参数为 3 epoch、imgsz 640、batch 4、cpu、workers 0，产物位于 `runs/train/smoke_v4/`。通过标准为完成 3 轮训练、验证并生成 `weights/best.pt`。合成数据上的 mAP 为随机水平，仅用于验证流程可运行。

本机实测（Python 3.10.8、ultralytics 8.4.148、torch 2.14.0+cpu）：v4 参数量 17,552,134，79.3 GFLOPs，321 层，3 epoch 约 0.09 小时。

正式实验建议使用云 GPU，操作见 `KAGGLE.md`：Kaggle Notebooks（每周 30 小时 P100）、AutoDL 或恒源云、Colab。上传后同样先执行 `pip install ultralytics==8.4.148 && python install_custom_modules.py`，再运行 `python train_v8.py --variant vN`。四个变体的训练超参必须一致，见 `ABLATION.md`。

## 换机运行

将整个 `src` 目录复制到新机器，建议删除 `runs/`（训练产物，可在新机器重新生成）。新机器上需要重做三件事：

| 事项 | 原因 |
|---|---|
| 重跑 `install_custom_modules.py` | 补丁写入该机器的 ultralytics 源码，不在本目录内 |
| 修改 `VisDrone.yaml` 的 `path` | 不同机器的数据集路径不同 |
| 重新安装 ultralytics 与 torch | 环境不能跨机器复制 |

### 环境验证

```bash
python 环境验证.py
```

检查项：

| 步骤 | 内容 |
|---|---|
| 1 | Python 版本（ultralytics 支持 3.8 至 3.12） |
| 2 | 核心依赖、上游声明依赖与可选依赖逐项导入测试 |
| 3 | 显卡、CUDA、sm 架构匹配、GPU 运算，按显存给出配置建议 |
| 4 | 5 个自定义模块是否已注册到 `base_modules` 与 `repeat_modules` |
| 5 | `yolov8m.pt` 是否存在，并加载权重统计参数量（官方值 25,902,640） |
| 6 | `VisDrone.yaml` 的 `path` 是否有效，images 与 labels 是否配对，标签格式抽检 |
| 7 | 代码文件是否齐全，4 份 yaml 的 `nc` 是否等于 10 |

附加参数：

```bash
python 环境验证.py --full                 # 运行 test_modules.py：构建 4 个变体并前向（约 1 至 3 分钟）
python 环境验证.py --bench --imgsz 1024   # 实测训练速度并估算总时长
```

`--bench` 从 batch 8 开始逐档下调直至显存可容纳，输出单次迭代耗时、每 epoch 耗时与 100 epoch 总时长。该脚本只读检查，不修改环境。

### 显卡检查（RTX 50 系列）

RTX 5060 Ti 为 Blackwell 架构（sm_120）。若 PyTorch 的 CUDA 版本过旧，`torch.cuda.is_available()` 为 True，但首次 GPU 运算报错：

```
CUDA error: no kernel image is available for execution on the device
```

```bash
python 显卡检查.py          # 基础检查与 GPU 前向、反向运算
python 显卡检查.py --full    # 使用真实 v4 模型运行（需先注册模块）
```

修复命令（以 PyTorch 官网当前提供的索引为准，CUDA 12.8 及以上）：

```bash
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 显存配置（8GB）

```bash
python train_v8.py --variant v4
```

| 参数 | 默认 | 说明 |
|---|---|---|
| `--batch -1` | 采用 | 显存探测：实测前向与反向峰值显存，乘以 1.3 安全系数后取可容纳的最大 batch。不使用 ultralytics AutoBatch（Windows WDDM 会将共享内存计入显存导致虚报）。1024 下结果一般为 3 至 4 |
| `--imgsz 1024` | 采用 | 与原代码一致；若探测 batch 小于 2，降到 800 或 640 |
| `--workers 8` | 采用 | i5-14600KF 的 14 核可满足数据增强吞吐 |
| `--cache disk` | 采用 | 使用内存缓存（`ram`）在 VisDrone 全量数据下易超出内存 |

四个变体的 `imgsz`、`epochs`、`optimizer`、`lr0` 必须一致。

P2 检测分支（stride=4）在 imgsz=1024 时特征图为 256×256，激活占用高于标准 YOLOv8m，这是 8GB 显存下 batch 只能取 2 至 4 的原因。

### 时间预估（训练集 6,471 张，RTX 5060 Ti 8GB，AMP）

| imgsz | 约 min/epoch | 100 epoch | 200 epoch | 四个变体（各 100 epoch） |
|---|---|---|---|---|
| 640 | 4 至 5 | 7 至 9 h | 14 至 18 h | 约 1.5 天 |
| 800 | 7 至 8 | 12 至 14 h | 24 至 28 h | 约 2 天 |
| 1024 | 11 至 15 | 18 至 25 h | 36 至 50 h | 约 3 至 4 天 |

实测：1024 / batch 3 约 60 分钟每 epoch。测速命令：

```bash
python train_v8.py --variant v1 --epochs 3 --imgsz 1024 --batch -1 --name _speedtest
```

跑完查看每个 epoch 用时（或 `runs/train/_speedtest/results.csv`），删除该目录即可。Kaggle P100 的算力与 5060 Ti 接近，优势在 16GB 显存与多会话并行。

`一键运行.bat` 的适配逻辑：无 NVIDIA 显卡时安装 CPU 版 torch；自动下载 `yolov8m.pt`（带镜像回退）；提供合成数据与冒烟测试选项。

## 模型导出

训练产物可导出为部署格式（需先运行 `install_custom_modules.py`）：

```bash
python export_model.py --weights C:/yolo_runs/train/visdrone_v4/weights/best.pt --format onnx --simplify
python export_model.py --weights ... --format onnx --half --dynamic
python export_model.py --weights ... --format engine --device 0      # TensorRT（需 GPU）
```

- 默认输出到 `<权重目录>/export/`，可用 `--out` 指定；`weights/` 或 `weights/export/` 下的 `best.onnx` 与 `best.engine` 会自动进入服务端权重候选，可在前端模型选择器中切换。
- 也可用环境变量 `APP_WEIGHTS` 指向导出文件，服务端按后缀选择后端（`pytorch`、`onnx`、`tensorrt`、`openvino`）。
- TensorRT engine 与导出机器的 GPU、驱动及 TensorRT 版本绑定，不能跨机复制。
- 可选参数：`--half`（FP16）、`--int8`（量化）、`--dynamic`（动态 batch 与尺寸）、`--opset 12`。

## 常见问题

### 包已安装但 import 报 ModuleNotFoundError

`pip list` 显示已安装但 `import cv2` 等失败，通常为 site-packages 中的包目录被部分删除、只剩 dist-info（磁盘清理工具、杀毒软件隔离或中断的 pip 卸载都可能造成）。

```bash
python 环境自检.py          # 只检查：扫描 dist-info/RECORD 与关键模块导入
python 环境自检.py --fix    # 修复：覆盖式重装受损包
```

修复命令（不使用 `--force-reinstall`，避免卸载流程中断后再次残留）：

```bash
pip install --ignore-installed --no-deps opencv-python certifi kiwisolver mpmath polars requests
```

### polars 报 unknown feature flag: 'sse3'

polars 启动时进行 CPU 指令集自检，部分机器无法获取 cpuid 时误报。设置环境变量跳过：

```bash
set POLARS_SKIP_CPU_CHECK=1        # cmd；bash 使用 export
```

`train_v8.py`、`test_modules.py`、`环境自检.py` 与 `一键运行.bat` 内部已设置该变量。

## 自定义模块注册原理

`parse_model()` 中只有 `base_modules` 内的模块执行通道推导与宽度缩放，未注册模块进入 `else` 分支，参数原样传入且不缩放：

```python
if m in base_modules:
    c1, c2 = ch[f], args[0]
    c2 = make_divisible(min(c2, max_channels) * width, 8)
    args = [c1, c2, *args[1:]]
else:
    c2 = ch[f]
```

`install_custom_modules.py` 执行三项操作：复制模块文件到 ultralytics 模块目录、在模块包 `__init__.py` 中导出、将类名加入 `tasks.py` 的 `base_modules` 并导入 `tasks` 命名空间。会重复堆叠的模块（如 `VoVGSCSP`）还需加入 `repeat_modules`，否则 yaml 中的 `repeats` 不会被应用，结构会静默变浅。`installer.py` 已处理 `REPEAT_NAMES`。

## 与原附录代码的差异

| 编号 | 原问题 | 处理 |
|---|---|---|
| P0-1 | `YOLO(weights, cfg)` 将配置传给 `task` 参数，改进未生效 | 改为 `YOLO(yaml).load(weights)`，并挂接模块与损失 |
| P0-2 | 两份 yaml 不可加载（`backbone: ...` 占位、v5 字段） | 改为完整 v8 结构，含 `scale: m` |
| P0-3 | 自定义模块未注册，进入 `else: c2=ch[f]` 分支 | `install_custom_modules.py` 幂等写入 `base_modules` 并导出 |
| P0-4 | `nc: 80` | 改为 `nc: 10` |
| P0-5 | 多 Detect 头加 anchors | 单 Detect 输出多尺度，anchor-free |
| P0-6 | `device` 固定 `'0'` | 探测 `torch.cuda` 自适应；无 GPU 的正式训练退出（码 3），提供 `--force-cpu` |
| P1-1 | NWD 公式缺少 `/4` 与 `sqrt` | `W2 = 中心距² + 宽高差²/4`，`1 - exp(-sqrt(W2)/C)` |
| P1-2 | `clamp_` 原地修改输入 | 改为 `clamp` |
| P1-3 | 除零与空正样本批次产生 NaN | `target_scores_sum = max(..., 1)`，空批次返回 0 |
| P1-4 | DySample 门控只衰减、卷积位置在 2× 分辨率后 | 改为可学习偏移上采样；1×1 卷积前移到低分辨率 |
| P1-5 | DualConv 串联、无 shuffle、无激活 | 改为并联、通道重排与 BN/SiLU |
| P1-6 | EMA 注意力缺少 BN 与激活 | 补充 BN 与 SiLU，命名为 EMA-lite |
| P2-1 | `imgsz=[1024,1280]` | 改为整数 `imgsz` |
| P2-2 | `cache=True` | 改为 `cache='disk'` |
| P2-3 | `mixup=0.5` | 改为 `mixup=0.0` |
| P2-4 | `augment=True` 为无效参数 | 删除 |
| P2-6 | `exist_ok=True` 覆盖实验 | `exist_ok=False` |
| P2-7 | patience 注释与取值不一致 | 统一为 50 |
| P2-8 | warmup 偏长、AdamW 学习率偏高 | `warmup_epochs=5`、`lr0=5e-4` |
| P2-9 | 不可复现 | 增加 `deterministic=True` |

## 待确认事项

1. NWD 超参 `C`：ultralytics 内部 bbox 以 stride 归一化后的格点为单位，`C=12` 为经验值，建议在 `{6, 8, 12, 16, 20}` 上扫描。
2. `copy_paste=0.3` 仅在数据集包含 `segment` 标注时生效；纯检测标注下可删除。
3. P2 的延迟问题：可用 `v3` 或 `v4` 剪除 P5 分支；如需完全去掉 P2，删除 yaml 中 node 18 至 20 并将 `Detect` 输入改为 `[23, 26, 29]`。
4. DySample 命名：当前实现为单组轻量版本；如需完全复现原论文，需补充分组与 `pixel_unshuffle('pl')` 分支。
5. Slim-Neck 引用：`gsconv.py` 按 Slim-Neck by GSConv 论文结构整理，来源 `github.com/AlanLi1997/slim-neck-by-gsconv`，使用需遵守其许可证并在论文中引用。
6. ultralytics 版本：不同版本的 `parse_model` 通道逻辑略有差异；如遇通道相关错误，按报错定位版本差异。

## 结果可复现说明

原代码的 `nc=80` 如为真实训练配置，则论文指标可能并非来自该代码；修正后需重跑关键实验，保证论文描述、代码与权重三者一致。

## 局部人群密度

`server/services/crowd.py` 的全局密度以整帧人数除以整帧面积计算，局部聚集会被平均。现于计数之后追加网格局部密度计算（`server/services/local_density.py` 与 `rust_density/`）：

- 画面按 `cols × rows` 划分（默认 4×4），可通过 `APP_CROWD_LOCAL_GRID_COLS/ROWS` 调整。
- 每个人按检测框底边中点归格，`pedestrian` 记 1，`people` 记 `people_weight`。
- 每格密度为该格加权人数除以格面积。面积来源优先级：手填面积、手填比例尺、北斗实测 GSD、行人框尺寸估算。估算以肩宽 0.45 m 除以 pedestrian 框宽度中位数为基准，宽高比异常的框不参与，框宽不足 1 像素时改用身高先验 1.65 m 兜底；结果标记 `estimated`。无任何依据时只返回局部人数。
- 斜拍画面按横带估算 GSD 并线性拟合，每行网格使用各自的地面面积。
- 峰值格作为热点按同一套阈值分级；`risk_level` 取全局等级与局部峰值等级中较严重者。

视频路径逐帧计算，核心算法以 Rust 动态库实现（无第三方依赖），Python 通过 ctypes 调用；动态库缺失或加载失败时回退到等价的 Python 实现。逐帧统计使用有界序列（默认 300 点）与累计量，内存不随帧数增长；局部网格做 EMA 平滑，连续 3 帧越线触发告警，连续 5 帧回落解除；每 300 帧将中间统计写入任务目录的 `partial_stats.json`。

```bash
cd src/rust_density
python build.py    # 生成 server/native/local_density.dll（或 .so / .dylib）
```

性能（本机，300 框每帧，含 Python 调用与结果组装）：ndarray 输入时 Python 回退约 338 µs/帧，Rust 约 25 µs/帧；视频路径的 list 输入约从 170 µs 降至 80 µs/帧。详见 `rust_density/README.md`。
