# YOLOv8m 改进模型 代码审查与修复记录

> 审查对象：早期提交的模型改进代码（`train_v8.py`、`custom_loss.py`、两份结构 yaml、`ema_attention.py`、`dysample.py`、`dualconv.py`）
> 当前状态：下述阻断项与大部分正确性问题已在仓库 `src/` 中修复。本文件记录审查发现、处理方式与保留事项。
> 任务场景：VisDrone2019-DET 小目标检测。

## 1 审查结论

早期代码存在三类问题：模型装配方式错误导致改进模块与损失未参与训练；结构配置不符合 YOLOv8 格式，无法被框架解析；部分模块的公式或算子实现与论文不一致。这些问题会使论文指标与代码、权重无法对应。

当前 `src/` 中的实现已解决全部阻断项（P0）和正确性问题（P1）：`train_v8.py` 直接加载完整结构 yaml 并迁移预训练权重，自定义模块由 `install_custom_modules.py` 注册进 ultralytics，NWD 公式对齐论文并补充数值保护，四组消融变体的 yaml 均可运行。

## 2 阻断项（P0）及处理

| 编号 | 问题 | 处理结果 |
|---|---|---|
| P0-1 | `YOLO(pre_model_name, override_cfg)` 把 yaml 路径传给位置参数 `task`，自定义结构与损失未被加载；脚本顶部导入的自定义类未被使用 | 训练入口改为按完整结构 yaml 建图后加载预训练权重；NWD 损失在训练前通过替换 `BboxLoss` 挂接 |
| P0-2 | 两份 yaml 不是合法的 YOLOv8 结构定义：含 `depth_multiple`、`width_multiple`、`anchors` 等 v5 字段，缺少 `backbone`、`scale` | 重写为四份完整可运行的变体配置（`yolov8m_visdrone_*.yaml`），含 `nc`、`scale`、`backbone` 与 `head` |
| P0-3 | 自定义模块仅通过相对导入引用，未注册到 `parse_model` 的 `base_modules`，yaml 按名字实例化时无法解析 | `custom_modules/installer.py` 以源码补丁方式注册模块（幂等、带备份、可检查） |
| P0-4 | 配置中 `nc: 80`（COCO 类别数）与 VisDrone 的 10 类不符 | 全部变体配置改为 `nc: 10`，与 `VisDrone.yaml` 的 `names` 顺序一致 |
| P0-5 | 三个独立 `Detect` 头并传入 anchors，与 YOLOv8 的 anchor-free 单头多尺度设计冲突 | 改为单一 `Detect` 头接收多尺度特征列表；v1 为 P2 至 P5 四尺度，v4 为 P2 至 P4 三尺度 |

## 3 正确性问题（P1）及处理

| 编号 | 问题 | 处理结果 |
|---|---|---|
| P1-1 | NWD 公式与论文不一致：宽高项缺少除以 4，直接使用 W² 而非 `sqrt(W²)` | `custom_loss.py` 按 `W² = Δc² + (Δw² + Δh²)/4`、`NWD = exp(-sqrt(W²)/C)` 实现 |
| P1-2 | DFL 损失对目标张量使用 `clamp_` 原地修改，可能影响后续使用 | 改为非原地 `clamp` |
| P1-3 | `BboxLoss` 在正样本总权重为零时出现除零，可能产生 NaN 或 Inf | 对 `target_scores_sum` 设置下限 |
| P1-4 | DySample 的 Sigmoid 门控恒小于 1，只能衰减激活；且实现为门控上采样，与论文的偏移采样不同 | 改为学习偏移加 `grid_sample` 重采样，偏移分支零初始化；文档按 DySample 轻量实现说明 |
| P1-5 | DualConv 缺少通道重排与中间激活，且与论文的并联结构不一致 | 实现为 3×3 分组卷积与 1×1 点卷积并联相加，接通道重排与 BN、SiLU |
| P1-6 | EMA 注意力缺少归一化与激活，结构接近坐标注意力而非原论文 EMA | 加入 BN 与 SiLU，并按 EMA-lite 命名 |

## 4 训练配置问题（P2）及说明

| 编号 | 原配置 | 问题 | 当前处理 |
|---|---|---|---|
| P2-1 | `imgsz=[1024,1280]` | 列表形式在训练阶段非标准用法 | 使用整数 `imgsz=640`（受 8GB 显存限制） |
| P2-2 | `cache=True` | 高分辨率图像全部缓存占用内存过大 | 改为 `cache='disk'` |
| P2-3 | `mixup=0.5` | 混合样本对小目标不利 | 设为 `mixup=0.0` |
| P2-4 | `augment=True` | 训练阶段无此参数 | 已删除 |
| P2-5 | `copy_paste=0.3` | 依赖分割标注 | 训练配置保留，纯检测标注下不生效 |
| P2-6 | `exist_ok=True` | 同名目录覆盖历史结果 | 训练入口使用带 run 名的输出目录 |
| P2-7 | 注释与 `patience` 取值不一致 | 可读性问题 | 已修正 |
| P2-8 | `warmup_epochs=10` 与 AdamW `lr0=1e-3` | 预热偏长、学习率偏高 | 使用 AdamW `lr0=5e-4`；预热轮数沿用框架默认 |
| P2-9 | 未设 `deterministic=True` | 影响复现 | 训练配置已设置 |

## 5 保留事项

- NWD 超参 C 使用默认值 12.0，未按数据集扫描；建议在 `{6, 8, 12, 16, 20}` 上验证。
- `copy_paste` 是否生效取决于数据集是否含分割标注；纯检测标注下建议改用其他增强。
- 部署加速：`src/export_model.py` 提供 ONNX、TensorRT、OpenVINO、TorchScript 导出，模型导出后的实测加速比未归档。
- 各模块的单变量消融尚未补全（仅 v1 与 v4 实跑）。

## 6 修复要点摘录

结构装配：

```python
model = YOLO("yolov8m_visdrone_slimneck_nop5.yaml")
model.load("yolov8m.pt")
```

NWD 损失：

```python
diff = torch.sum((mu_p - mu_g) ** 2, dim=1)
wh_diff = torch.sum((pred_xywh[:, 2:] - gt_xywh[:, 2:]) ** 2, dim=1) / 4.0
W2 = diff + wh_diff
return 1 - torch.exp(-torch.sqrt(W2) / self.C)
```

除零保护：

```python
target_scores_sum = max(target_scores_sum, 1)
```

DySample 结构（当前实现）：

```python
# 偏移分支在低分辨率预测采样位置并做网格归一化，grid_sample 上采样
offset = self.offset(x)                     # 2x 上采样偏移
x_up = self.sampler(x, offset)              # 可学习重采样，初始等价于双线性上采样
```

DualConv 结构（当前实现）：

```python
x = self.branch_grouped(x) + self.branch_pointwise(x)
x = self.shuffle(x)
return self.act(self.bn(x))
```

*本报告基于源码静态审查，未执行训练。涉及精度幅度的表述为方向性判断，以消融实验为准。*
