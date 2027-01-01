# 改进 YOLOv8m 小目标识别模型 实验分析报告

> 对象：基于改进 YOLOv8m 与北斗定位的人群密度监测与踩踏预警系统（VisDrone2019-DET）
> 依据：训练产物（`C:\yolo_runs\train\visdrone_v1`、`visdrone_v4`）与源码（`src/` 下结构配置、`custom_modules/`、`custom_loss.py`、`train_v8.py`）
> 训练环境：RTX 5060 Ti 8GB（sm_120 / CUDA 12.8），imgsz 640，batch 4，v1 与 v4 各约 10 小时

## 1 技术方案

在 YOLOv8m（anchor-free、单 Detect 头、DFL 回归）基线上，针对无人机视角小目标与密集场景叠加以下改进：

| 改进点 | 作用 | 实现形态 |
|---|---|---|
| P2 检测分支 | 新增 stride=4 检测头，提高小目标召回 | v1、v4 均保留 |
| NWD 损失 | 以归一化 Wasserstein 距离替代部分 IoU 项，对小框位置偏差更敏感 | 替换 `ultralytics` 的 `BboxLoss` |
| EMA-lite 注意力 | 通道与空间门控 | 各尺度 Neck 后插入 |
| DySample 上采样 | 可学习偏移的动态上采样 | Neck 上采样处 |
| 轻量化卷积 | 降低参数量与计算量 | v1 使用 DualConv；v4 使用 Slim-Neck（GSConv / VoVGSCSP） |
| 剪除 P5（仅 v4） | 去掉 stride=32 分支，抵消 P2 的计算开销 | v4 为三尺度 |

本次实跑的两个变体：

- v1（基线）：DualConv，四尺度（P2/P3/P4/P5），24.89M 参数，mAP@0.5 = 0.4563
- v4（推荐）：Slim-Neck，剪除 P5，三尺度（P2/P3/P4），17.55M 参数 / 79.3 GFLOPs，mAP@0.5 = 0.4457

数据集：VisDrone2019-DET，10 类（pedestrian、people、bicycle、car、van、truck、tricycle、awning-tricycle、bus、motor），训练 6471 张，验证 548 张。单图目标数量多，部分图像包含 902 个目标。

## 2 实现核查

### 2.1 结构装配

- 检测头为单 Detect 多尺度输出，v1 通道组合 `[96, 192, 384, 576]`，v4 为 `[96, 192, 384]`。
- 自定义模块通过 `install_custom_modules.py` 向 ultralytics 源码写入补丁完成注册，否则 `parse_model` 不会执行通道推导与宽度缩放。
- 从 `yolov8m.pt` 迁移预训练权重：v1 匹配 270/632 项，v4 匹配 238/811 项。

### 2.2 EMA-lite 注意力（`custom_modules/ema_attention.py`）

沿高度与宽度方向全局池化，经 1×1 卷积融合（BN 与 SiLU），3×3 分组卷积提取局部上下文，Sigmoid 生成门控回乘。该结构属于坐标注意力的轻量变体，并非原 EMA（Efficient Multi-Scale Attention）的三支路结构；代码与文档中均按 EMA-lite 命名。

### 2.3 DySample（`custom_modules/dysample.py`）

预测每个输出位置的采样偏移（零初始化，初始状态等价于半像素对齐上采样），通过 `grid_sample` 完成重采样。相对原实现的两处修正：将“插值乘以 Sigmoid 门控”（门控值恒小于 1，只能衰减激活）改为学习偏移；1×1 点卷积置于低分辨率侧，理论计算量约为上采样后执行的 25%。

### 2.4 DualConv 与 GSConv

- DualConv：3×3 分组卷积与 1×1 点卷积并联相加，接通道重排与 BN、SiLU。参数量约为同通道标准 3×3 卷积的 36%。
- GSConv / VoVGSCSP（Slim-Neck，v4 使用）：GSConv 由标准卷积分支与深度可分离卷积分支拼接后通道重排；VoVGSCSP 作为 C2f 的轻量替代。

### 2.5 NWD 损失（`custom_loss.py`）

按论文形式实现：`W² = Δcx² + Δcy² + (Δw² + Δh²)/4`，`NWD = exp(-sqrt(W²)/C)`，`loss = 1 - NWD`。与 DFL 组合后替换 `ultralytics.utils.loss.BboxLoss`。数值处理包含：`eps` 防止开方零梯度，`target_scores_sum` 下限保护，空正样本批次返回与计算图相连的 0。超参 C 默认 12.0，代码注释建议在 `{6, 8, 12, 16, 20}` 上扫描，本次训练使用默认值。

### 2.6 训练配置

`imgsz=640, batch=4, optimizer=AdamW(lr=5e-4), patience=50, cos_lr, close_mosaic=10, auto_augment=randaugment, mosaic=1.0, copy_paste=0.3, mixup=0.0, seed=42, deterministic=True, amp=True, workers=8, cache=disk`。

## 3 问题分析

### 3.1 实测精度与公开数字的差距

实测 mAP@0.5 为 v1 0.4563、v4 0.4457（imgsz 640），与 54.5%（imgsz 1024）存在约 9 个百分点的差距。主要原因在于输入分辨率：小目标检测中 1024 相对 640 通常有接近 10 个百分点的差距。在论文或答辩材料中使用 54.5% 时，需说明该数字对应的分辨率与训练配置，或改用实测值。

### 3.2 模块命名与实现的一致性

`EMAAttention` 实为坐标注意力的轻量变体，`DySample` 为学习偏移的简化实现。论文中应如实命名为 EMA-lite、DySample-lite，并说明与原论文实现的差异；若写作“采用原论文结构”，将与代码不符。

### 3.3 类别不均衡

验证集各类实例数差异大：car 14064 个，bicycle 1287 个，awning-tricycle 532 个。尾部类别 AP 偏低：v1 中 bicycle 0.199、awning-tricycle 0.179，v4 相近。小目标与长尾分布叠加，是整体精度难以提升的主要因素。

### 3.4 显存限制

8GB 显存下 imgsz=1024 会溢出到共享内存，吞吐降至约 1.7 张/秒，本地训练只能采用 640，限制了精度上限。

### 3.5 训练轮次与早停

`patience=50` 使两组训练在 117 至 118 轮停止，最佳轮次出现在 67 至 76 轮，150 轮预算未用满。有限数据下继续训练收益有限，但也未验证更充分收敛的结果。

### 3.6 其他

- NWD 的超参 C 未调参，对小目标尺度敏感，可能仍有 1 至 2 个百分点的提升空间。
- `grid_sample` 无确定性反向实现，训练日志有 `warn_only` 警告，严格可复现性受影响。
- 数据集仅 6471 张，覆盖 10 类且分布不均衡，存在过拟合与泛化风险。
- P2 分支使最高分辨率特征图计算量增大，8GB 显存下 batch 只能取 4。

## 4 评估

有效的方面：

- 改进方向与问题对应：P2 针对小目标，NWD 针对小框定位，轻量化针对部署成本。
- 工程实现完整：模块注册、环境自检、双模式后端与完整训练日志齐全，结果可复现。
- 轻量化有效：v4 参数量减少 29.5%，mAP@0.5 仅下降约 1 个百分点。
- 训练数据有完整日志记录，设备、超参、结构摘要与各类别 AP 可查。

不足：

- 绝对精度一般，尾部类别 AP 偏低，与公开数字存在差距。
- 消融链不完整：仅运行 v1 与 v4，缺少 v2、v3 的单变量对照。
- 部分模块命名与原始论文不一致，需在论文中说明。

v1 与 v4 的定位：v1 精度更高，v4 效率更高。v4 的“推荐”应表述为效率与精度的权衡，实测中 v1 的 mAP@0.5 比 v4 高 1.23 个百分点。

## 5 改进建议

1. 统一精度口径：在 1024 分辨率下重新训练，或把材料中的数字改为 640 实测结果并注明分辨率。二者选其一。
2. 处理长尾类别：类别加权、难样本挖掘或类别平衡采样；对 bicycle、awning-tricycle、tricycle 增加 `copy_paste` 增强或过采样。
3. NWD 超参扫描：在 `{6, 8, 12, 16, 20}` 上选择最优值，VisDrone 目标偏小，C 可能需要更小。
4. 训练策略：放宽 `patience` 验证是否仍有提升；加入模型级 EMA 通常可提升 0.5 至 1 个百分点。
5. 推理增益：TTA 或多尺度测试；评估 P2 分支的剪枝空间；导出 FP16 或 INT8 降低部署成本。
6. 命名一致性：论文中使用 EMA-lite、DySample-lite 名称并附实现说明。
7. 补全消融：补跑 v2（仅 Slim-Neck）与 v3（仅剪 P5），形成 v1 至 v4 的单变量对照。
8. 数据侧：扩充尾部类别样本，或在增强中加大小尺度抖动范围。

## 附 关键数据

- 设备：RTX 5060 Ti，sm_120，显存 7.9 GB，torch 2.9.0+cu128（CUDA 12.8）
- v1：118 epochs / 9.30 h，最佳 epoch 68，all mAP@0.5 = 0.455，参数量 24,892,928
- v4：117 epochs / 9.98 h，最佳 epoch 67，all mAP@0.5 = 0.442，参数量 17,552,134，79.3 GFLOPs
- 结构摘要确认自定义模块生效：v1 含 DySample、EMAAttention、DualConv；v4 含 GSConv、VoVGSCSP
- 训练日志包含 `[register] 已启用 NWD BboxLoss`
