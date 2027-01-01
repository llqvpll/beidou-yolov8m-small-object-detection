# 基于北斗与改进 YOLOv8m 的小目标识别辅助系统 技术报告

> 分析对象：本仓库 `src/` 目录
> 证据口径：结论均来自仓库内源码、配置与 `src/报告数据.json`。
> 验证环境：Windows，Python 3.10.8，ultralytics 8.4.148；后端测试 396 项，Rust 测试 12 项。

## 1 概述

系统面向无人机航拍场景下的小目标识别，将三项功能整合到同一处理流程中：

1. 小目标检测：VisDrone 图像中 `pedestrian`、`bicycle`、`motor` 等目标常仅有十余像素，标准 YOLOv8m 的三尺度检测头（P3/P4/P5）在 P5（stride 32）上对这类目标响应较弱。项目在 YOLOv8m 上增加 P2 检测分支，并引入 NWD 损失、轻量化卷积与注意力模块。
2. 目标定位：将检测框与北斗/GNSS 定位结果绑定，给出目标的地理坐标。
3. 态势估计：在检测结果之上进行人群密度估计与分级预警，并支持经北斗短报文回传。

## 2 设计约束

系统实现遵循以下三条约束。

（1）缺失数据可表达。定位不可用、密度未标定、地理坐标无法换算时，接口返回空值并在 `message` 中说明原因，不以固定默认值代替。例如 `geo_map()` 在定位不可用或 GSD 未知时返回 `(None, None)`；人群密度在缺少面积标定时 `density` 为 `None`，只返回人数与画面占比。

（2）单点失败可降级。模型缺失、ultralytics 未安装、北斗模块未连接、视频编码器不可用时，服务以降级方式运行并如实标注状态，不中断其他功能。

（3）展示数据与实验产物同源。页面展示的训练曲线与指标来自对已加载权重所属训练目录的只读解析（`results.csv`、`args.yaml`）或由同一次训练产物重绘的配图，不使用独立写入的数值。

## 3 系统架构

### 3.1 分层结构

```
前端 SPA（原生 JavaScript，无构建）
  5 个视图：检测 / 任务 / 分析 / 北斗 / 设置
        │ 同源 HTTP，/api/v1 前缀
路由层   server/routers/   health meta detect video jobs files metrics track
契约层   server/schemas/   pydantic 模型
横切层   server/core/      deps（依赖注入） errors（统一错误结构） security telemetry
服务层   server/services/  model_registry inference jobs crowd metrics
                           beidou → gnss → nmea（实时）
                           track_store → gnss_track（离线）
配置层   server/config.py  pydantic-settings，APP_ 前缀环境变量
模型层   custom_modules/ + custom_loss.py + ultralytics YOLOv8m
```

### 3.2 部署形态

后端为单进程、单端口服务。`main.py` 以应用工厂构建 FastAPI 实例，生命周期内完成模型预热、任务库加载与定位源启动，最后将前端静态目录挂载在根路径。前端与 API 同源，不需要跨域配置与独立静态服务器。项目同时提供 `Dockerfile` 与 `docker-compose.yml`，主要交付形态为 Windows 本地进程。

### 3.3 请求流程

图像检测为同步接口：`POST /detect` 经 `InferenceService.detect()` 进入信号量，再通过 `asyncio.to_thread` 执行同步推理，返回检测框、北斗定位信息与人群密度结果。

视频检测为异步任务：`POST /video` 返回 `202` 与 `job_id`，后台协程逐帧推理并写出结果视频，客户端通过 `GET /jobs/{job_id}` 轮询进度，通过 `GET /files/{job_id}/{filename}` 获取结果。

## 4 模块组成

| 模块 | 文件 | 职责 |
|---|---|---|
| 应用入口 | `server/main.py` | 应用工厂、生命周期、中间件（GZip、运行指标、关联 ID、CORS）、路由与静态资源装配 |
| 配置 | `server/config.py` | 类型化配置；权重候选顺序、GSD 换算、切片与人群阈值等派生属性 |
| 依赖注入 | `server/core/deps.py` | 单例服务的惰性构造与路由依赖 |
| 异常体系 | `server/core/errors.py` | 统一错误结构与全局异常处理器 |
| 运行指标 | `server/core/telemetry.py` | HTTP 请求计数与耗时，`GET /metrics` 输出 Prometheus 文本格式 |
| 模型注册表 | `services/model_registry.py` | 权重探测与加载、后端类型判定、模型切换、双模式降级 |
| 推理服务 | `services/inference.py` | 图像、切片与视频推理，NMS，编码器探测与回读校验 |
| 任务管理 | `services/jobs.py` | 视频任务库（原子写入、上限与过期清理、并发信号量）与后台协程 |
| 人群密度 | `services/crowd.py` | 人数统计、密度分级、局部网格、自动 GSD 与透视校正、逐帧序列 |
| 局部密度 | `services/local_density.py` | 网格局部密度计算，Rust 动态库与纯 Python 回退 |
| 北斗服务 | `services/beidou.py` | 像素坐标到地理坐标的换算（GSD 来源） |
| 定位源 | `services/gnss.py` | 串口、回放、模拟源的选取与读取线程 |
| NMEA 解析 | `services/nmea.py` | GGA、RMC、GSA、GSV 解析与校验和验证 |
| 离线轨迹 | `services/gnss_track.py`、`track_store.py` | 存储卡日志导入、时间索引、插值查询与对齐 |
| 训练指标 | `services/metrics.py` | 只读解析训练产物 |
| 自定义模块 | `custom_modules/*.py` | EMA-lite、DySample、DualConv、GSConv 及注册工具 |
| 损失函数 | `custom_loss.py` | NWD 损失、DFL 损失与数值保护 |

## 5 关键实现

### 5.1 模型改动

v4 的结构定义见 `yolov8m_visdrone_slimneck_nop5.yaml`，包含两项改动：

- Slim-Neck 轻量化：Neck 中 `C2f` 替换为 `VoVGSCSP`，下采样卷积替换为 `GSConv`。GSConv 由标准卷积分支与深度可分离卷积分支拼接后做通道重排。
- 剪除 P5：去掉 stride=32 分支，检测头改为 P2/P3/P4 三尺度，以抵消新增 P2 分支的计算开销。

其余组件：

- P2 检测分支（v1 基线的四尺度方案）：增加 stride=4 输出，提高小目标召回。
- EMA-lite 注意力：沿高度与宽度方向全局池化，经 1×1 卷积与归一化后由 3×3 分组卷积与 Sigmoid 生成门控。该实现属于坐标注意力的轻量变体，并非原 EMA 的三支路结构，文档与代码中均按 EMA-lite 命名。
- DySample 上采样：预测采样偏移并通过 `grid_sample` 重采样；偏移分支零初始化，1×1 卷积置于低分辨率侧，较在上采样后做通道融合减少计算量。
- DualConv：3×3 分组卷积与 1×1 点卷积并联相加，接通道重排与 BN、SiLU。参数量约为同通道标准 3×3 卷积的 36%。
- NWD 损失：按论文形式实现 `W² = Δc² + (Δw² + Δh²)/4`，`NWD = exp(-sqrt(W²)/C)`，损失为 `1 - NWD`，与 DFL 组合后替换 `ultralytics.utils.loss.BboxLoss`。

### 5.2 自定义模块注册

ultralytics 的 `parse_model()` 仅对 `base_modules` 中的模块执行通道推导与宽度缩放；未注册的模块会进入 `else` 分支，参数原样传入。`custom_modules/installer.py` 通过源码补丁完成注册：复制模块文件至 `ultralytics/nn/modules/`，在 `__init__.py` 追加导出，将类名加入 `tasks.py` 的 `base_modules` 与 `repeat_modules`，并追加导入使类进入 `parse_model` 的命名空间。补丁幂等，修改前备份 `.bak` 文件，提供 `is_installed()` 检查。NWD 损失不需要修改源码，通过替换 `loss_mod.BboxLoss` 生效。

### 5.3 图像与视频推理

- 切片推理：按 `SLICE_SIZE=640`、`SLICE_OVERLAP=0.2` 划分重叠网格，逐块推理后把坐标平移回原图并做按类 NMS。回退顺序为 SAHI（可选）、内置切片、标准推理。
- 视频链路：由推理服务自行控制帧读取与写出。结果文件固定命名为 `result_<job>.<ext>`，与上传文件 `input.<ext>` 区分。编码器先试写小样并回读，写出后回读校验帧数，`codec` 字段报告文件中的实际编码。目标路径含非 ASCII 字符时先写至 ASCII 临时目录，校验通过后移动到最终位置。
- 跳帧复用：`APP_VIDEO_FRAME_STRIDE` 控制每隔 N 帧推理一次（默认 1），中间帧复用上一次检测框；检测总数按实际推理帧统计（`stats.inferred_frames`）。

### 5.4 北斗实时链路与 NMEA 解析

定位源按 `auto`、`serial`、`file`、`mock` 选择，`auto` 下优先串口、其次回放文件，均不可用时标记为 `unavailable`。串口扫描依据设备名、描述与制造商中的关键词排序；多个设备均不匹配时返回空，不任意选取。

数据过期判定：`age > GNSS_STALE_S`（默认 5 秒）为 stale，超过 `GNSS_MAX_AGE_S`（默认 30 秒）为 dead。`usable` 要求定位质量字段处于有效集合且经纬度非空。

NMEA 解析支持 GGA、RMC、GSA、GSV，校验和为逐字符异或并丢弃校验失败语句；GSV 多句按 talker 合并；空字段返回 `None`。`POST /beidou/reload` 可重新扫描设备。

### 5.5 存储卡日志离线链路

离线轨迹对应“模块连接单片机，MCU 将 NMEA 语句与时间戳写入存储卡，事后与视频一并导入”的使用方式。

- 时间戳格式自动识别：`iso`、`unix`、`unix_ms`、`hms`、`ticks`、`none`。
- 时间索引：缺失时间戳时以相邻间隔中位数还原采样节奏，标记 `absolute=False`。
- 查询：`at()` 使用边界钳位与二分查找；连续量线性插值并保留 7 位小数，离散量取临近点，结果标记 `interpolated`。
- 对齐：`align(origin_s)` 设定视频第 0 秒对应的日志时刻；未对齐时结果标记 `aligned=False`。
- 诊断：`diagnose()` 返回时间戳类型分布、历元间隔、时钟偏移中位数、跳过行数与样例行。

### 5.6 像素坐标换算

换算基准为 GSD（米/像素），由 `Settings.geo_gsd` 统一提供，前端与后端使用同一取值。以画面中心为原点计算东、北方向位移（米），再换算为经纬度增量；经度换算引入纬度余弦修正，极区直接返回 `None`。未标定且允许估算时使用 `GEO_ESTIMATE_GSD`，并在结果中标记 `estimated=true`。

### 5.7 人群密度与聚集预警

- 计数口径：`pedestrian` 记 1，`people`（密集人群标注）按 `people_weight`（默认 1.0）折算，两类原始计数分别上报。
- 密度计算需要标定：面积来源优先级为手填面积、手填比例尺、北斗实测 GSD、行人框尺寸估算。自动估算取 pedestrian 框宽度中位数为基准（肩宽 0.45 m），宽高比异常的框不参与，框宽不足 1 像素时改用身高先验（1.65 m）兜底。斜拍画面按横带估算 GSD 并线性拟合，每行网格使用各自的地面面积。
- 分级阈值（人/m²）：低于 1 为正常，1 至 2 为关注，2 至 4 为警戒，高于 4 为危险；警戒及以上计为预警。
- 局部密度：画面划分为 `cols × rows` 网格，每个人按检测框底边中点归格，峰值格作为热点；`risk_level` 取全局等级与局部峰值等级中较严重者。
- 视频处理：网格密度做 EMA 平滑，连续 N 帧越线触发告警，连续 M 帧回落解除；序列采用有界缓冲（默认 300 点），每 300 帧写出一次 `partial_stats.json`。
- 局限：人群密集时遮挡导致漏检增加，计数存在系统性偏低。该指标适用于中低密度的态势判断与相对趋势比较，不宜作为精确人数计量依据。

### 5.8 训练指标服务

只读解析已加载权重所属训练目录中的 `results.csv`、`args.yaml`、对比表与配图，单例加载并缓存。配图优先取 `src/figures/` 重绘目录，避免训练结束时生成的曲线与页面指标取自不同轮次。

### 5.9 前端

`index.html` 包含图标定义与 5 个视图容器，样式与脚本外链为 `app.css`、`core.js`、`visual.js`、`app.js`，全部通过 `window.BDS` 命名空间组织，无构建步骤。

- 视图切换通过类名切换实现，支持 `Alt+1` 至 `Alt+5` 与 `Ctrl+K` 命令面板。
- 网络层基于 `fetch` 与 `AbortController`，`Api.request()` 返回统一结构并回显 `x-request-id`；`probe()` 按候选路径探测后端前缀。
- 置信度过滤在前端完成：后端按低阈值返回候选框，滑块仅过滤已返回结果。
- 渲染层使用 Canvas 绘制检测框与热力图，SVG 绘制图表；热力图由低分辨率离屏画布放大并模糊叠加。动态文本经 `U.esc()` 转义，缺失值显示为“—”。
- 后端不可用时进入演示模式，界面顶部显示提示。

## 6 实验数据

### 6.1 模型对比

VisDrone 验证集 548 张，imgsz 640，conf 0.001，iou 0.6。

| 模型 | 参数量 | GFLOPs | mAP@0.5 | mAP@0.5:0.95 | P | R |
|---|---|---|---|---|---|---|
| 标准 YOLOv8m-VisDrone | 25,862,110 | 78.7 | 0.42619 | 0.25182 | 0.5596 | 0.4332 |
| v1 四尺度（P2 + DySample/EMA-lite/DualConv） | 24,892,928 | 99.1 | 0.45469 | 0.25390 | 0.5713 | 0.4528 |
| v4 Slim-Neck + 剪 P5（三尺度） | 17,552,134 | 78.7 | 0.44235 | 0.24646 | 0.5566 | 0.4418 |

相对基线的变化：

| 对比 | ΔmAP@0.5 | ΔmAP@0.5:0.95 | 参数量 | GFLOPs |
|---|---|---|---|---|
| v1 对标准 | +2.85 pp | +0.21 pp | −3.7% | +25.9% |
| v4 对标准 | +1.62 pp | −0.54 pp | −32.1% | 0 |
| v4 对 v1 | −1.23 pp | − | −29.5% | −20.6% |

训练设置：两个 run 请求 150 轮，分别于 118 与 117 轮早停；imgsz 640，batch 4，AdamW，lr0 5e-4，RTX 5060 Ti 8GB。

| run | 峰值 mAP@0.5（轮次） | fitness 选中轮 mAP@0.5（轮次） | mAP@0.5:0.95 |
|---|---|---|---|
| visdrone_v1 | 0.45627（76） | 0.45560（68） | 0.24750 |
| visdrone_v4 | 0.44573（74） | 0.44383（66） | 0.24666 |

### 6.2 类别级增益（AP@0.5）

| 类别 | 标准 | v1 | Δ（v1 对标准） | v4 | Δ（v4 对标准） |
|---|---|---|---|---|---|
| pedestrian | 0.4598 | 0.5215 | +6.17 | 0.5040 | +4.42 |
| people | 0.3543 | 0.4272 | +7.29 | 0.4206 | +6.63 |
| motor | 0.4832 | 0.5430 | +5.98 | 0.5271 | +4.39 |
| car | 0.7896 | 0.8303 | +4.07 | 0.8295 | +3.99 |
| bus | 0.6359 | 0.6050 | −3.09 | 0.5975 | −3.84 |
| bicycle | 0.1858 | 0.2016 | +1.58 | 0.1665 | −1.93 |

增益集中在行人、人群与摩托车等小目标类别以及 car；bus 有所下降，剪除 P5 后 bicycle、truck 进一步回落，说明 P5 分支对较大尺度目标仍有贡献。

## 7 已知局限

工程方面：

1. 上传体积校验在请求体读入内存后进行，大文件会先完整占用内存再被拒绝。
2. 模型切换接口无并发保护，切换瞬间的显存占用接近翻倍；训练指标缓存不随模型切换失效。
3. 鉴权（`APP_ENABLE_AUTH`）与 CORS 允许来源默认值为开发配置，直接暴露到非可信网络前需修改。
4. 自定义模块通过修改 site-packages 注册，升级或重装 ultralytics 后需重新执行；`is_installed()` 以类名字符串判断，判据较弱。
5. 任务库持久化为 JSON 文件，适合单机单用户；重启前未完成的任务保持 `processing` 状态，无自动对账。
6. 视频任务输出目录默认不自动删除（可通过 `APP_JOB_PRUNE_OUTPUT` 开启淘汰时清理）。
7. 前端 `app.js` 为单文件，无模块划分与前端测试。

算法方面：

1. 实测 mAP@0.5 为 44.6% 至 45.6%（imgsz 640），与 54.5%（imgsz 1024）的公开数字存在差距，主因是输入分辨率与显存限制。
2. 各项改动（P2、EMA-lite、DySample、DualConv、NWD）未做单变量消融，现有数据无法拆分各自贡献；NWD 的超参 C 未调参。
3. 类别分布不均衡，bicycle、awning-tricycle 等长尾类别 AP 偏低。
4. 缺少端到端帧率与显存占用的归档实测，现有算力数据为 GFLOPs 代理指标。

## 8 结论

系统在工程实现上覆盖了从训练、导出到推理服务与前端展示的完整链路，并针对缺失数据表达、降级运行与数据同源三项约束做了统一处理。模型改进在 imgsz 640 条件下相对标准 YOLOv8m 取得 +2.85 pp（v1）与 +1.62 pp（v4）的 mAP@0.5 提升，v4 参数量减少 32.1%。主要不足在于绝对精度受分辨率限制、缺少单变量消融与实时性实测，以及若干单机部署方向的可靠性问题（见第 7 节）。
