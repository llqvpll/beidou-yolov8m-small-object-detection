# 消融实验方案

本目录提供四组结构配置，用于对比两项改动各自的贡献。目的是形成单变量对照的消融结果。

## 1 改动内容

改动 A：Slim-Neck（GSConv / VoVGSCSP）

- Neck 中的 `C2f` 替换为 `VoVGSCSP`，下采样卷积替换为 `GSConv`。
- 来源：论文 *Slim-neck by GSConv: A lightweight-design for real-time detector architectures*，官方实现 `github.com/AlanLi1997/slim-neck-by-gsconv`。
- 说明：DualConv 为本项目自定义模块，GSConv 为已发表并有复现基础的方法；两者同属 Neck 轻量化，适合做对照。
- 新增文件：`custom_modules/gsconv.py`（含 `GSConv`、`GSBottleneck`、`VoVGSCSP`）。

改动 B：剪除 P5 检测分支

- 保留 P2（stride=4）分支，删除 P5（stride=32）分支，检测头由四尺度变为三尺度。
- 思路参考 DRS-YOLO（Meas. Sci. Technol. 36 095413, 2025）：增加高分辨率分支的同时剪除低分辨率分支。
- 说明：VisDrone 中较大尺度目标较少，P5 的贡献有限；P2 分支会增加推理延迟（公开测例中 Jetson 上由 31.8 ms 增至 60.6 ms）。增加 P2 并剪除 P5 可将计算量集中到小目标尺度。

## 2 四组配置

| 变体 | 配置文件 | Slim-Neck | P5 分支 | 检测尺度 | 说明 |
|---|---|---|---|---|---|
| v1 | `yolov8m_visdrone_improved.yaml` | 否（DualConv） | 保留 | P2/P3/P4/P5 | 基线 |
| v2 | `yolov8m_visdrone_slimneck.yaml` | 是 | 保留 | P2/P3/P4/P5 | 仅更换轻量 Neck |
| v3 | `yolov8m_visdrone_p2_nop5.yaml` | 否 | 剪除 | P2/P3/P4 | 仅剪除 P5 |
| v4 | `yolov8m_visdrone_slimneck_nop5.yaml` | 是 | 剪除 | P2/P3/P4 | 两项改动合并（推荐） |

单变量原则：v2 相对 v1 只改变 Neck 卷积块；v3 相对 v1 只改变检测尺度；v4 为两项改动的合并。

预期方向（需实测确认）：

| 对比 | 参数量 / GFLOPs | mAP | 延迟 |
|---|---|---|---|
| v1 至 v2 | 下降（Neck 变轻） | 持平或小幅变化 | 下降 |
| v1 至 v3 | 下降（少一个尺度头） | 持平或小幅上升（小目标尺度权重集中） | 下降 |
| v1 至 v4 | 明显下降 | 上升 | 明显下降 |

实测结果以本机 `runs/` 下的 `results.csv` 为准；不同基线、分辨率与训练配置的数字不能直接比较。

## 3 运行方式

```bash
pip install ultralytics
python install_custom_modules.py     # 注册 GSConv / VoVGSCSP 等模块
# 重新打开终端
python test_modules.py               # 自检

# 四组依次运行（--variant 切换）
python train_v8.py --variant v1 --name visdrone_v1
python train_v8.py --variant v2 --name visdrone_v2
python train_v8.py --variant v3 --name visdrone_v3
python train_v8.py --variant v4 --name visdrone_v4
```

训练后查看 `runs/train/visdrone_v*/results.csv` 与 `weights/best.pt`，或执行 `yolo val model=runs/train/visdrone_v4/weights/best.pt data=VisDrone.yaml` 获取指标。

显存提示：imgsz=1024 加 P2 分支时显存占用较高。如无法运行，可降低 `--batch`（如 4）或 `--imgsz`（如 768），四组需使用同一套超参。

## 4 已完成的结构验证

1. 结构推演：按 ultralytics `parse_model` 的通道计算规则检查四份 yaml：
   - 所有 `from` 索引合法；
   - `EMAAttention` 与 `DySample` 的 `in == out` 约束成立；
   - `GSConv` 输出通道为偶数（内部按 `c2 // 2` 拆分）；
   - 检测头输入通道递增（v1/v2 为 `[96,192,384,576]`，v3/v4 为 `[96,192,384]`）。
2. 安装器验证：在临时目录执行补丁，确认 `GSConv` 与 `VoVGSCSP` 写入 `base_modules`，`VoVGSCSP` 同时写入 `repeat_modules`（否则 yaml 中的 `repeats=3` 不会传入构造函数）；补丁后文件可编译，重复执行幂等。

尚未验证：实际训练的 mAP 与推理延迟，需在 GPU 环境运行确认。

## 5 后续可选项

1. SAHI 切片推理（`github.com/obss/sahi`）：不修改模型、不需重训，VisDrone 上公开报告 AP 提升 6.8%（切片微调后累计 12.7%）；可与北斗地理坐标换算结合。
2. NWD 的完整使用：当前仅用于损失函数，论文原意还包括标签分配与 NMS。
3. MPDIoU 或 Focaler-WIoU 对比实验：用于验证 NWD 在本数据集上的有效性。
4. 部署导出：`export_model.py` 导出 ONNX 或 TensorRT 后实测延迟。
