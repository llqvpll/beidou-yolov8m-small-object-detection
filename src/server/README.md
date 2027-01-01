# 推理后端（FastAPI）

本项目后端服务，提供目标检测、视频任务、人群密度分析、北斗定位与训练指标查询接口，并托管前端单页应用。本文件是后端接口说明与配置参考。

## 1 快速开始

首次使用双击 `src/首次安装.bat`（创建项目内 `.venv` 并安装 `server/requirements.txt`），之后双击 `src/启动应用.bat` 启动后端并打开独立应用窗口。可用环境变量 `APP_PORT`（默认 8000）修改端口。

```bash
# 安装依赖（ultralytics 与源码目录共用）
pip install -r server/requirements.txt
# 需要固定版本时：pip install -r server/requirements-lock.txt
# torch 单独安装：CPU 版见 requirements.txt 注释；RTX 50 系列使用 cu128 版

# 启动（启动时自动注册自定义模块，然后启动 uvicorn）
python server/run.py
# 自定义端口：APP_PORT=8080 python server/run.py

# 文档
# Swagger UI: http://localhost:8000/docs
# ReDoc:      http://localhost:8000/redoc
# OpenAPI:    http://localhost:8000/openapi.json
```

Docker 部署：

```bash
docker compose -f server/docker-compose.yml up --build
```

## 2 架构

```
server/
├── main.py            # create_app() 工厂、lifespan、中间件（GZip / 指标 / 关联 ID / CORS）
├── run.py             # 启动器（注册自定义模块后启动 uvicorn）
├── desktop.py         # 桌面启动器（pywebview 原生窗口 / Edge --app / 默认浏览器）
├── config.py          # 配置（pydantic-settings，APP_ 前缀）
├── logging_setup.py   # 日志（控制台 / 可选 JSON，注入 request_id）
├── core/
│   ├── errors.py      # 统一异常与错误结构
│   ├── security.py    # 可选 API Key 鉴权
│   ├── deps.py        # 依赖注入（配置、单例服务、人群参数表单依赖）
│   └── telemetry.py   # /metrics 运行指标（Prometheus 文本格式）
├── services/          # 业务逻辑（不依赖 FastAPI）
│   ├── model_registry.py   # 模型注册表（后端判定、权重切换、run_dir 探测）
│   ├── inference.py        # 推理（标准 / 内置切片 / sahi / 视频）
│   ├── crowd.py            # 人群密度、局部网格、自动 GSD、透视校正
│   ├── local_density.py    # 局部密度（Rust 动态库 + Python 回退）
│   ├── jobs.py             # 视频任务库（原子写入、上限清理、并发信号量）
│   ├── beidou.py / beidou_sms.py   # 北斗定位服务 / 短报文编码
│   ├── gnss*.py / nmea.py          # 定位源、星座、精度、授时、轨迹、NMEA 解析
│   ├── track_store.py      # 存储卡日志导入与查询
│   ├── metrics.py          # 训练产物只读解析
│   ├── drawing.py / image_io.py / classes.py
├── schemas/           # Pydantic 契约（common / detection / video）
├── routers/           # HTTP 路由（health / meta / detect / video / jobs / files / metrics / track）
├── static/            # 前端单页应用（挂在根路径，见 static/README.md）
├── native/            # Rust 动态库产物目录（不入库）
├── tests/             # pytest 测试
├── Dockerfile / docker-compose.yml / .dockerignore
├── requirements.txt / requirements-lock.txt / .env.example
└── README.md
```

设计参考：[full-stack-fastapi-template](https://github.com/tiangolo/full-stack-fastapi-template)（分层与依赖注入）、[roboflow/inference](https://github.com/roboflow/inference)（ModelManager 与标准 CV API 结构）。

## 3 运行模式

后端启动时探测环境，进入以下两种模式之一，接口结构不变：

| 模式 | 条件 | `/detect` 行为 | `/video` 行为 |
|---|---|---|---|
| `real` | ultralytics 可用、自定义模块已注册、找到权重 | 返回检测结果 | 异步执行视频推理 |
| `demo` | 缺少 ultralytics 或权重，或设置 `APP_FORCE_DEMO=true` | 返回 `mode:"demo"`、空检测列表与提示 | 返回 `503 MODEL_NOT_READY` |

每个响应与 `GET /api/v1/status` 均包含 `mode` 字段，前端据此切换界面状态。

## 4 接口

所有业务接口位于 `/api/v1` 前缀下，探针接口位于根路径。

### 4.1 健康检查与元信息

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/` | 前端页面（`server/static/index.html`） |
| GET | `/info` | 服务信息（project、version、docs、openapi、api_prefix、frontend） |
| GET | `/healthz` | 存活探针，返回 `{"status":"ok"}` |
| GET | `/health` | 健康检查（前端探测别名） |
| GET | `/readyz` | 就绪探针 |
| GET | `/api/v1/health` | `/health` 的带前缀别名（不进入 OpenAPI） |
| GET | `/api/v1/status` | 运行状态（`StatusResponse`） |
| GET | `/api/v1/classes` | 检测类别列表（`ClassInfo[]`） |
| GET | `/api/v1/beidou` | 北斗定位信息 |
| GET | `/api/v1/models` | 权重候选与加载情况 |
| POST | `/api/v1/beidou/reload` | 重新扫描定位源 |
| POST | `/api/v1/models/switch` | 切换当前加载的权重 |

`StatusResponse` 示例：

```json
{
  "mode": "real",
  "device": "0",
  "model": {"weights": "…/best.pt", "backend": "pytorch", "format": "pt",
            "device": "0", "cuda_name": "NVIDIA GeForce RTX 5060 Ti",
            "classes": 10, "loaded": true, "run": "visdrone_v4",
            "params": 17552134, "layers": 540},
  "classes": [{"id": 0, "name_en": "pedestrian", "name_zh": "行人", "color": "#32CD32"}],
  "beidou": {"lat": 28.169, "lon": 112.944, "alt": 50.0, "satellites": 12, "real": false},
  "engine_available": true,
  "slicing_available": true,
  "message": null
}
```

- `model.run`：权重所属训练目录名；`model.params` 与 `model.layers` 由已加载权重的张量统计得到，可与训练记录交叉核对。
- `model.backend`：按权重后缀判定，取值 `pytorch`、`onnx`、`tensorrt`、`openvino`、`tflite`。
- `ClassInfo`：`{id, name_en, name_zh, color}`，共 10 类，顺序与训练一致。

### 4.2 图像检测

#### POST `/api/v1/detect`（multipart 表单）

| 字段 | 类型 | 默认 | 说明 |
|---|---|---|---|
| `file` | file | - | 图片文件（与 `image` 二选一） |
| `image` | string | - | base64 data URL |
| `conf` | float | `0.25` | 置信度阈值 |
| `iou` | float | `0.45` | NMS IoU |
| `imgsz` | int | `640` | 推理尺寸 |
| `max_det` | int | `300` | 最大检测框数 |
| `slice` | bool | `false` | 启用切片推理 |
| `draw` | bool | `false` | 返回服务端绘制图（`annotated`） |
| `strict` | bool | `false` | 为 `true` 时演示模式返回 `503` |
| `return_original` | bool | `false` | 返回原图（`original`） |
| `area_m2` | float | - | 画面实际覆盖面积（m²），用于密度计算 |
| `meters_per_px` | float | - | 比例尺（米/像素），与 `area_m2` 二选一 |
| `local_enabled` | bool | - | 是否计算局部密度 |
| `local_cols` / `local_rows` | int | - | 局部网格列数 / 行数 |
| `auto_gsd` | bool | - | 是否按行人框尺寸自动估算 GSD |
| `person_width_m` | float | - | 行人参考肩宽（米） |
| `min_gsd_boxes` | int | - | 自动估算所需最少行人框数 |
| `gsd_bands` | int | - | 透视校正横带数 |
| `gsd_min_per_band` | int | - | 每带最少行人框数 |

后 8 项为人群密度请求级覆盖参数，不传或传 `null` 时沿用服务端配置（`APP_CROWD_*`），显式给出时仅作用于本次请求。`/detect/json`、`/detect/batch`、`/video` 同样支持。

```bash
curl -X POST http://127.0.0.1:8000/api/v1/detect \
  -F "file=@frame.jpg" -F "local_cols=8" -F "local_rows=6" -F "auto_gsd=false"
```

#### POST `/api/v1/detect/json`（JSON）

```json
{"image": "data:image/jpeg;base64,....", "conf": 0.25, "iou": 0.45,
 "imgsz": 640, "max_det": 300, "slice": false, "draw": false,
 "strict": false, "return_original": false,
 "local_cols": 8, "local_rows": 6, "auto_gsd": false}
```

#### POST `/api/v1/detect/batch`（多图，最多 16 张）

`files: file[]` 加与 `/detect` 相同的表单字段。响应为 `{"count": int, "results": [{"filename": str, ...DetectResponse}]}`。

#### DetectResponse

```json
{
  "mode": "real",
  "width": 640, "height": 480,
  "detections": [
    {"class_id": 3, "name_en": "car", "name_zh": "小汽车", "conf": 0.87,
     "bbox": {"x1": 120.5, "y1": 80.0, "x2": 210.3, "y2": 160.2},
     "lon": 112.94401, "lat": 28.16899}
  ],
  "original": "data:image/jpeg;base64,... | null",
  "annotated": "data:image/jpeg;base64,... | null",
  "device": "cpu",
  "engine": "standard | slice | sahi | null",
  "beidou": {"lat": 28.169, "lon": 112.944, "alt": 50.0, "satellites": 12, "real": false},
  "message": null,
  "elapsed_ms": 366.1,
  "crowd": { "...见 4.2.1..." }
}
```

`original` 与 `annotated` 仅在请求 `return_original=true` 或 `draw=true` 时返回 data URL，其余情况为 `null`。前端自行绘制时使用 `detections[]` 即可。

#### 4.2.1 人群密度与局部密度

`crowd` 在传入 `area_m2` 或 `meters_per_px` 时给出密度与分级；未标定时只返回人数与画面占比，`density` 为 `null`。局部密度在人数统计之后按网格计算，位于 `local` 字段。

```json
{
  "count": 8, "count_pedestrian": 8, "count_people": 0, "people_weight": 1.0,
  "area_m2": 100.0, "density": 0.08,
  "level": {"key": "normal", "zh": "正常", "alert": false},
  "occupancy_ratio": 0.0032, "calibrated": true,
  "thresholds": {"watch": 1.0, "warn": 2.0, "danger": 4.0},
  "area_estimated": false, "perspective_corrected": false,
  "gsd_m_per_px": null, "gsd_near_m_per_px": null, "gsd_far_m_per_px": null,
  "gsd_quality": null, "gsd_n_boxes": null, "gsd_method": null, "gsd_height_m_per_px": null,
  "local": {
    "engine": "rust", "method": "foot_point_grid",
    "grid": {"cols": 4, "rows": 4}, "calibrated": true, "cell_area_m2": 6.25,
    "counts": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[8,0,0,0]],
    "densities": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[1.28,0,0,0]],
    "total_weighted": 8.0, "count_pedestrian": 8, "count_people": 0,
    "peak_count": 8.0, "peak_density": 1.28,
    "peak_level": {"key": "watch", "zh": "关注", "alert": false},
    "peak_cell": {"row": 3, "col": 0, "count": 8.0, "density": 1.28, "bbox_px": [0, 75, 25, 100]},
    "peak_share": 1.0, "global_density": 0.08, "concentration": 16.0,
    "occupied_cells": 1, "total_cells": 16,
    "estimated": false, "perspective": false,
    "thresholds": {"watch": 1.0, "warn": 2.0, "danger": 4.0}, "message": null
  },
  "risk_level": {"key": "watch", "zh": "关注", "alert": false},
  "risk_basis": "local_peak",
  "alert": false
}
```

- `local.counts` 与 `local.densities` 为按行优先的 `rows × cols` 网格；未标定时 `densities` 为 `null`。
- 每个人按 bbox 底边中点归格：`pedestrian(0)` 记 1，`people(1)` 记 `people_weight`。
- `risk_level` 取全局等级与局部峰值等级中较严重者，`risk_basis` 为 `global` 或 `local_peak`。
- 视频结果（`/jobs/{id}` 的 `result.stats.crowd`）另含 `peak_local_density`、`peak_local_level`、`local_alert_frames`、`series_local_density`。
- 计算优先调用 `server/native/` 的 Rust 动态库，缺失时回退 Python 实现，结果一致。
- 面积来源优先级：`area_m2`、`meters_per_px`、北斗实测 GSD、行人框尺寸估算。估算以 pedestrian 框宽度中位数除以参考肩宽（0.45 m），宽高比异常的框不参与，框宽小于 1px 时以身高先验（1.65 m）兜底，`gsd_method` 为 `width` 或 `height`。结果带 `area_estimated` 等字段，`message` 注明非实测。
- 斜拍画面按横带估算 GSD 并线性拟合，每行网格使用各自的地面面积；近远比例尺比值超出 [1.05, 8] 或带数据不足时回退整幅中位数。

### 4.3 视频检测（异步任务）

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/v1/video` | 提交视频，返回 `202` 与 `job_id` |
| GET | `/api/v1/jobs?limit=20` | 列出近期任务 |
| GET | `/api/v1/jobs/{job_id}` | 查询任务状态与结果 |
| GET | `/api/v1/files/{job_id}/{filename}` | 获取结果视频文件 |

流程：

1. `POST /api/v1/video`（表单：`file`、`conf`、`iou`、`imgsz`、`max_det`、`slice`、`area_m2`、`meters_per_px` 及人群密度覆盖参数）返回：

   ```json
   {"job_id": "a1b2c3d4e5f6", "status": "queued",
    "status_url": "/api/v1/jobs/a1b2c3d4e5f6",
    "message": "已加入队列"}
   ```

   `APP_ENABLE_AUTH=true` 时需带请求头 `X-API-Key`。演示模式返回 `503 MODEL_NOT_READY`。`slice=true` 对每帧启用切片推理，耗时增加，是否生效受 `APP_SLICE_ENABLED` 控制，`stats.slice` 回报实际结果。

2. 轮询 `GET /api/v1/jobs/{job_id}` 直至 `status` 为 `completed`：
   `status` 取值 `queued`、`processing`、`completed`、`failed`。

   ```json
   {"job_id": "a1b2c3d4e5f6", "status": "completed",
    "params": {"conf": 0.25, "iou": 0.45, "imgsz": 640, "max_det": 300, "slice": false},
    "progress": {"done": 300, "total": 300},
    "result": {
      "video_url": "/api/v1/files/a1b2c3d4e5f6/result_a1b2c3d4e5f6.mp4",
      "stats": {"total": 1234, "frames": 300, "inferred_frames": 300, "frame_stride": 1,
                "readback_frames": 300, "avg_per_frame": 4.11, "max_per_frame": 12,
                "class_count": [10, 3, 0, 120, 5, 1, 0, 0, 7, 2],
                "fps": 30.0, "size": [1280, 720], "codec": "h264",
                "requested_codec": "avc1", "bytes": 12345678, "slice": false},
      "codec": "h264", "container": ".mp4"
    },
    "error": null}
   ```

3. 结果视频通过 `result.video_url` 播放，文件接口返回视频流。

文件命名与编码约定：

- 结果文件固定为 `result_<job>.<ext>`，与上传文件 `input.<ext>` 区分，避免同名覆盖。
- 推理服务自行控制帧读取与写出，逐帧回调进度并绘制中文标签。
- 编码器按 `avc1`（H.264）、`mp4v`、`XVID` 顺序探测：先写 3 帧小样并回读，通过后进入候选；整片写完后统计可解码帧数，与已写帧数不一致则换用下一编码器。`codec` 字段报告文件中的实际编码，`requested_codec` 为请求值。
- 目标路径含非 ASCII 字符时先写入 ASCII 临时目录，校验通过后移动到最终位置（Windows 下 `avc1` 无法打开非 ASCII 路径）。
- OpenCV 未提供码率控制，720p/30fps 输出约 26 Mbps，如需压缩可外接 ffmpeg 重编码。

任务库（`output/jobs.json`）：

| 机制 | 配置 | 说明 |
|---|---|---|
| 条数上限 | `APP_JOB_MAX_ITEMS`（默认 200） | 超出时按创建时间淘汰最旧的已结束任务；排队与处理中任务不淘汰 |
| 过期时长 | `APP_JOB_TTL_HOURS`（默认 72，0 关闭） | 已完成与失败任务超过时长老化 |
| 连带清理 | `APP_JOB_PRUNE_OUTPUT`（默认 false） | 淘汰时是否删除任务输出目录 |
| 原子写入 | - | 先写 `jobs.json.tmp` 再替换，避免写入中断损坏文件 |

视频性能：

| 配置 | 默认 | 说明 |
|---|---|---|
| `APP_VIDEO_FRAME_STRIDE` | 1 | 每 N 帧推理一次；大于 1 时中间帧复用上一次检测框。`stats.inferred_frames` 记录实际推理次数 |
| `APP_VIDEO_TRACK_REUSE` | true | 跳帧时中间帧是否复用检测框 |
| `APP_VIDEO_MAX_CONCURRENT` | 1 | 同时处理的视频任务上限；超出部分保持 `queued` |

跳帧时 `stats.total` 与 `class_count` 只按推理帧累加，人群密度曲线仍逐帧写入。

### 4.4 训练指标

只读解析已加载权重所属训练目录，前端不再硬编码指标：

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/metrics` | 已加载权重对应 run 的指标快照 |
| GET | `/api/v1/metrics/runs` | 列出各训练根目录下的可用 run |
| GET | `/api/v1/metrics/artifact/{name}` | 训练配图（`results.png`、PR 曲线、混淆矩阵等） |

数据来源：`<run>/results.csv`（逐 epoch 指标）、`<run>/args.yaml`（超参白名单字段）、`<runs_root>/对比_*.txt`（消融对比表，可选）。

`/api/v1/metrics` 主要字段：`available`、`run`、`run_dir`、`weights`、`epochs`、`params`、`layers`、`best`（epoch、mAP50、mAP50_95、precision、recall）、`last`、`curves`（逐 epoch 数组）、`args`、`artifacts`（配图列表）、`comparison`（消融对比）、`runs`（可用 run 列表）。

- `best` 按 mAP50 最大值取，与 ultralytics 选择 `best.pt` 的口径一致。
- 权重不在标准训练目录时 `available` 为 `false` 并给出 `reason`，接口正常返回。
- `artifact` 接口使用文件名白名单并校验路径穿越，非法名称返回 `404`。
- 结果在进程内缓存，`MetricsService.snapshot(force=True)` 可强制刷新。

### 4.5 运行指标与响应压缩

| 项 | 说明 |
|---|---|
| `GET /metrics` | Prometheus 文本格式（`text/plain; version=0.0.4`），暴露 `bds_http_requests_total{method,path,status}` 与 `bds_http_request_duration_seconds_sum/_count{method,path,status}` |
| 标签 | `path` 取路由模板（如 `/status`、`/detect`），未匹配路由记为 `other`，不包含参数值 |
| 压缩 | 全局 `GZipMiddleware`，带 `Accept-Encoding: gzip` 时压缩静态资源与较大 JSON |

## 5 统一错误结构

所有错误返回同一结构：

```json
{"error": {"code": "MODEL_NOT_READY", "message": "推理引擎不可用：ultralytics 未安装", "details": null},
 "request_id": "a1b2c3..."}
```

每个响应（含错误）带 `X-Request-ID` 响应头。

| code | HTTP | 含义 |
|---|---|---|
| `BAD_REQUEST` | 400 | 参数缺失或非法 |
| `UNAUTHORIZED` | 401 | 缺少或无效 API Key（启用鉴权时） |
| `NOT_FOUND` | 404 | 任务或文件不存在 |
| `UNSUPPORTED_MEDIA` | 415 | 不支持的媒体类型 |
| `PAYLOAD_TOO_LARGE` | 413 | 超过 `APP_MAX_UPLOAD_MB` 或 `APP_MAX_VIDEO_MB` |
| `MODEL_NOT_READY` | 503 | 演示模式不支持该操作 |
| `VALIDATION_ERROR` | 422 | 请求体或表单校验失败（`details` 含字段级错误） |
| `INTERNAL_ERROR` | 500 | 服务器内部错误 |
| `HTTP_<code>` | 其它 | 透传的 HTTP 异常 |

## 6 配置

环境变量前缀 `APP_`，可通过 `server/.env` 设置，完整清单见 `server/.env.example`。常用项：

| 变量 | 默认 | 说明 |
|---|---|---|
| `APP_PORT` / `APP_HOST` | `8000` / `0.0.0.0` | 监听地址 |
| `APP_CORS_ORIGINS` | `*` | 允许的前端来源（生产环境应显式指定） |
| `APP_PRELOAD_MODEL` | `true` | 启动即加载权重（false 为首次请求加载） |
| `APP_DEVICE` | `auto` | `auto`、`cpu`、`cuda`、`0` |
| `APP_INFERENCE_CONCURRENCY` | `1` | 并发推理数；GPU 建议 1 |
| `APP_FORCE_DEMO` | `false` | 为 true 时强制演示模式 |
| `APP_BEIDOU_LAT/LON/ALT/SATELLITES/REAL` | 长沙·岳麓 | 北斗演示坐标 |
| `APP_SLICE_ENABLED` / `SLICE_SIZE` / `SLICE_OVERLAP` / `SLICE_ENGINE` | `true` / `640` / `0.2` / `builtin` | 切片推理配置 |
| `APP_MAX_UPLOAD_MB` / `APP_MAX_VIDEO_MB` | `50` / `500` | 上传上限 |
| `APP_ENABLE_AUTH` / `APP_API_KEY` | `false` / `""` | 视频接口鉴权 |
| `APP_WEIGHTS` | 空 | 显式指定权重路径，优先级最高 |
| `APP_RUNS_DIRS` | `C:/yolo_runs/train;<项目>/runs/train` | 训练产物根目录 |
| `APP_RUN_NAMES` | `visdrone_v4,visdrone_v3,visdrone_v2,visdrone_v1` | 正式 run 名（按优先级） |
| `APP_FALLBACK_RUN_NAMES` | `smoke_v4,smoke_v4-2,gpu_check` | 兜底 run 名 |
| `APP_METRICS_ENABLED` | `true` | 是否暴露训练指标接口 |
| `APP_METRICS_COMPARE_GLOB` | `对比_*.txt` | 消融对比文件名 |
| `APP_VIDEO_CODEC` | `avc1` | 视频输出首选编码器 |
| `APP_VIDEO_FRAME_STRIDE` / `TRACK_REUSE` / `MAX_CONCURRENT` | `1` / `true` / `1` | 跳帧复用与并发限流 |
| `APP_JOB_MAX_ITEMS` / `TTL_HOURS` / `PRUNE_OUTPUT` | `200` / `72` / `false` | 任务库上限、过期时长、输出目录清理 |
| `APP_CROWD_ENABLED` | `true` | 启用人群密度分析 |
| `APP_CROWD_PEOPLE_WEIGHT` | `1.0` | `people` 类每框折算人数 |
| `APP_CROWD_WATCH/WARN/DANGER` | `1.0/2.0/4.0` | 密度分级阈值（人/m²） |
| `APP_CROWD_LOCAL_ENABLED` | `true` | 计算局部密度网格 |
| `APP_CROWD_LOCAL_GRID_COLS/ROWS` | `4/4` | 网格列数与行数 |
| `APP_CROWD_LOCAL_SMOOTH_ALPHA` | `0.35` | 视频网格 EMA 平滑系数 |
| `APP_CROWD_LOCAL_CONFIRM_FRAMES/RELEASE_FRAMES` | `3/5` | 告警触发与解除帧数 |
| `APP_CROWD_CHECKPOINT_FRAMES` | `300` | 中间统计落盘间隔（帧） |
| `APP_CROWD_AUTO_GSD` | `true` | 自动估算 GSD |
| `APP_CROWD_PERSON_WIDTH_M` | `0.45` | 行人参考肩宽（米） |
| `APP_CROWD_PERSON_HEIGHT_M` | `1.65` | 身高先验（米） |
| `APP_CROWD_AUTO_GSD_MIN_BOXES` | `8` | 自动估算最少行人框数 |
| `APP_CROWD_AUTO_GSD_BANDS` / `MIN_PER_BAND` | `16/3` | 透视校正横带数与每带最少框数 |

权重解析顺序（`weights_candidates`）：

```
APP_WEIGHTS（若设置，可为 .pt / .onnx / .engine）
对 RUN_NAMES 中的每个名字，遍历 RUNS_DIRS 各根目录：
  <根>/<run名>/weights/best.pt                              （始终列入，优先）
  <根>/<run名>/weights/best.onnx | best.engine              （存在时追加）
  <根>/<run名>/weights/export/best.onnx | best.engine       （存在时追加）
再对 FALLBACK_RUN_NAMES 做同样遍历
```

取第一个存在的文件。run 名在外层、根目录在内层，正式 run 的产物优先于兜底 run。

模型后端按权重后缀判定：`.pt` 为 `pytorch`，`.onnx` 为 `onnx`，`.engine`/`.trt` 为 `tensorrt`，`.xml` 为 `openvino`，`.tflite` 为 `tflite`。`/api/v1/models` 与 `/api/v1/status` 返回 `backend` 与 `format` 字段；前端模型选择器可切换到导出的 ONNX 或 TensorRT 权重。导出方法见 `src/README.md`。

排查：`GET /api/v1/models` 返回全部候选及是否存在；`GET /api/v1/status` 的 `model.run` 与 `model.params` 可核对加载的权重（v4 为 17,552,134）。

## 7 前端对接要点

| 约定 | 说明 |
|---|---|
| API 前缀 | 全部接口在 `/api/v1/` 下 |
| 类别信息 | `GET /api/v1/classes` 返回 `ClassInfo[]` |
| 图片结果 | `original` 与 `annotated` 为 data URL，仅在请求对应参数时返回 |
| 错误结构 | 统一错误结构（第 5 节） |
| 视频任务 | 提交返回 `202`，轮询 `/jobs/{id}` |
| 检测入口 | `/detect` 接收 multipart，`/detect/json` 接收 JSON |

JSON 格式的检测请求必须发送到 `/detect/json`；发送到 `/detect` 会返回 `400 BAD_REQUEST`，因为该端点的 `file` 与 `image` 为表单字段。

对接流程：

1. `GET /api/v1/status` 读取 `mode`、`classes`、`beidou` 初始化界面。
2. 上传图片：`POST /api/v1/detect`（`draw=true` 获取标注图，或使用 `detections[].bbox` 自行绘制）。
3. dataURL 或摄像头帧：`POST /api/v1/detect/json`。
4. 置信度过滤：前端传 `conf` 或对返回的候选框做二次过滤。
5. 视频：`POST /api/v1/video` 获取 `job_id`，轮询 `/api/v1/jobs/{job_id}`，用 `result.video_url` 播放。
6. 训练指标：`GET /api/v1/metrics`，配图使用 `/api/v1/metrics/artifact/{name}`。

## 8 部署

桌面应用与 PWA：

- 首次使用双击 `src/首次安装.bat`，创建 `.venv` 并安装 `server/requirements.txt`（含 pywebview）。
- 之后双击 `src/启动应用.bat`，优先使用 `.venv` 中的 Python 启动后端并以原生窗口（WebView2，pywebview）打开；未安装 pywebview 时回退 Edge/Chrome `--app` 模式，关闭窗口即停止服务。
- 独立 exe：在 `src` 下执行 `python build_desktop.py --mode full`，生成 `%LOCALAPPDATA%/Programs/BDS-YOLO/BDS-YOLO.exe`，运行时不依赖 Python 与浏览器；用户数据（输出、窗口存储、app.log）位于 `%LOCALAPPDATA%/BDS-YOLO/`。
- 也可在浏览器打开后选择“安装为应用”，以 standalone 模式运行。相关文件：`static/manifest.webmanifest`、`static/sw.js`、`static/icons/`。

部署说明：

- 容器镜像：`ghcr.io/llqvpll/beidou-yolov8m-small-object-detection:latest`（CPU 版后端，由 `.github/workflows/docker.yml` 在标签推送或手动触发时构建；本地使用 `docker compose -f server/docker-compose.yml up --build`）。
- 健康检查：`GET /healthz`（liveness）与 `GET /readyz`（readiness）；是否处于真实推理模式查看 `/api/v1/status` 的 `mode`。
- 前端 `server/static/` 挂载在根路径 `/`，与 API 同源；`StaticFiles` 在所有路由注册之后挂载。
- 生产环境建议显式配置 `APP_CORS_ORIGINS`，开启 `APP_ENABLE_AUTH` 保护视频接口，GPU 机器使用 cu128 版 torch，`APP_WORKERS` 保持 1；前后端分离部署时可将 `server/static/` 交给 Nginx 或 CDN。

## 9 测试

```bash
# 合约测试（强制演示模式，无需模型与权重）
APP_FORCE_DEMO=true pytest server/tests -q

# 完整测试（有 ultralytics 与权重时额外执行真实推理集成测试）
pytest server/tests -q
```

| 文件 | 覆盖 |
|---|---|
| `test_api.py` | 健康检查、`/` 归前端、`/info`、探针别名、status/classes/beidou/models 契约、detect 校验、演示降级、严格 503、超限 413、任务 404、视频 503 |
| `test_crowd.py` | 密度分级、局部网格、自动 GSD（宽高比过滤与身高先验）、斜拍透视校正、有界序列、EMA 与滞回 |
| `test_local_density.py` | Rust 与 Python 引擎一致性、`row_areas` 逐行面积、异常输入回退 |
| `test_video.py` | 编码器候选与探测、回读校验、`_read_fourcc`、绘制函数、跳帧复用、中文目录端到端 |
| `test_jobs.py` | 任务库原子写、上限与 TTL 淘汰、活跃任务保护、并发限流、slice 与 crowd 参数透传 |
| `test_inference_params.py` | 统一推理入口的切片回退、人群密度请求级覆盖、接口参数校验 |
| `test_model_registry.py` | 后端后缀判定、导出权重候选发现、`/models` 与 `/status` 字段 |
| `test_telemetry.py` | `/metrics` 计数与标签、gzip 压缩 |
| `test_gnss*.py`、`test_nmea.py`、`test_beidou_sms.py`、`test_track*.py` | 定位源、NMEA 解析、星座与精度、授时、短报文、存储卡轨迹 |
| `test_metrics_figures.py`、`test_figure_tool.py`、`test_real.py` | 训练指标解析、配图路径防护、真实模式全链路（需权重） |

本机结果：演示模式 396 项通过；缺少 ultralytics、权重或 VisDrone 原图时相关用例自动跳过。另有 Rust `cargo test` 12 项、前端 JS 语法检查（`node --check`）。

## 10 目录与文件清单

入口与配置：

| 文件 | 作用 |
|---|---|
| `server/run.py` | 启动器（注册自定义模块后启动 uvicorn） |
| `server/main.py` | 应用工厂、生命周期、中间件、路由与前端挂载 |
| `server/desktop.py` | 桌面应用启动器 |
| `server/config.py` | 配置定义与权重候选顺序 |
| `server/logging_setup.py` | 日志配置（request_id 注入） |

核心与业务服务：

| 文件 | 作用 |
|---|---|
| `server/core/errors.py` | 异常体系与错误结构 |
| `server/core/security.py` | API Key 鉴权 |
| `server/core/deps.py` | 依赖注入 |
| `server/core/telemetry.py` | 运行指标 |
| `server/services/model_registry.py` | 模型注册表（后端判定、权重切换、run_dir 探测） |
| `server/services/inference.py` | 推理（标准、切片、sahi、视频，跳帧复用，编码器校验） |
| `server/services/crowd.py` | 人群密度、局部网格、自动 GSD 与透视校正 |
| `server/services/local_density.py` | 局部密度（Rust 动态库与 Python 回退） |
| `server/services/jobs.py` | 任务库（原子写入、上限与 TTL 清理、并发信号量） |
| `server/services/beidou.py` / `beidou_sms.py` | 北斗定位与短报文编码 |
| `server/services/gnss*.py` / `nmea.py` | 定位源、星座、精度、授时、轨迹与 NMEA 解析 |
| `server/services/track_store.py` | 存储卡日志导入与查询 |
| `server/services/metrics.py` | 训练产物只读解析 |
| `server/services/drawing.py` / `image_io.py` / `classes.py` | 标签绘制、图像编解码、类别元信息 |

接口、前端与测试：

| 文件 | 作用 |
|---|---|
| `server/routers/*` | HTTP 路由：health、meta、detect、video、jobs、files、metrics、track |
| `server/schemas/*` | Pydantic 契约（common、detection、video） |
| `server/static/*` | 前端单页应用（HTML、CSS、JS、PWA） |
| `server/native/README.md` | Rust 动态库目录说明 |
| `server/tests/*` | pytest 测试（见第 9 节） |

部署与依赖：

| 文件 | 作用 |
|---|---|
| `server/Dockerfile` / `docker-compose.yml` / `.dockerignore` | 容器化（多阶段构建，含 Rust 编译） |
| `server/requirements.txt` / `requirements-lock.txt` | 依赖声明与锁定版本 |
| `server/.env.example` | 环境变量示例 |
