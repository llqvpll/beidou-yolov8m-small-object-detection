# 北斗 · 改进 YOLOv8m 小目标识别辅助系统：推理后端（FastAPI）

> 给前端团队：本文件是后端与前端之间的唯一契约。前端是一个独立任务，
> 只需消费下面定义的 `GET/POST /api/v1/...` 接口即可。后端已做到生产级：
> 分层架构、统一异常、关联 ID、双模式（真实/演示）优雅降级、异步视频任务、健康检查、OpenAPI 文档。

---

## 1. 快速开始

> 只想跑起来：首次双击 `修正版代码/首次安装.bat`（创建项目内 `.venv` 并安装 `server/requirements.txt`），
> 之后双击 `修正版代码/启动应用.bat` 即可：自动找 Python、起后端并打开独立应用窗口，全程无需命令行。
> 换端口用 `set APP_PORT=8080`；不想自动开浏览器设 `BDS_NO_BROWSER=1`。

```bash
# 1) 安装依赖（推理框架 ultralytics 与「修正版代码」共用）
pip install -r server/requirements.txt
#    需要固定一组已验证版本时：pip install -r server/requirements-lock.txt
#    torch 需单独装：CPU 版见 requirements.txt 注释；RTX 50 系用 cu128 版

# 2) 启动（会自动把自定义模块注册进 ultralytics，再起 uvicorn）
python server/run.py
#    自定义端口： APP_PORT=8080 python server/run.py

# 3) 文档
#    Swagger UI : http://localhost:8000/docs
#    ReDoc      : http://localhost:8000/redoc
#    OpenAPI    : http://localhost:8000/openapi.json
```

Docker：

```bash
docker compose -f server/docker-compose.yml up --build
```

---

## 2. 架构（high-star 设计思路）

```
server/
├── main.py            # create_app() 工厂 + lifespan + 中间件链（GZip / 指标 / 关联 ID / CORS）
├── run.py             # 启动器（先注册自定义模块，再起 uvicorn）
├── desktop.py         # 桌面应用启动器（pywebview 原生窗口 / Edge --app / 默认浏览器）
├── config.py          # 类型安全配置（pydantic-settings，APP_ 前缀）
├── logging_setup.py   # 控制台 / 可选 JSON 日志，注入 request_id
├── core/
│   ├── errors.py      # 统一异常体系 + 全局异常处理器（错误信封）
│   ├── security.py    # 可选 API Key 鉴权
│   ├── deps.py        # 依赖注入（配置 / 单例服务 / 人群参数表单依赖）
│   └── telemetry.py   # /metrics 运行指标（HTTP 计数与耗时，Prometheus 文本格式）
├── services/          # 业务逻辑（不依赖 FastAPI）
│   ├── model_registry.py   # 模型注册表（后端判定 / 权重切换 / run_dir 探测）
│   ├── inference.py        # 推理：标准 / 内置切片 / sahi / 视频（跳帧、编码器探测）
│   ├── crowd.py            # 人群密度分级 + 局部网格 + 自动 GSD / 透视校正
│   ├── local_density.py    # 局部密度（Rust ctypes 加速 + 等价 Python 回退）
│   ├── jobs.py             # 视频任务库（原子落盘 / 上限清理 / 并发信号量）
│   ├── beidou.py           # 北斗定位服务
│   ├── beidou_sms.py       # 北斗短报文编码
│   ├── gnss.py             # 可插拔定位源（串口 / 回放 / 模拟）
│   ├── gnss_constellation.py  # 星座构成统计
│   ├── gnss_quality.py     # 定位精度档位
│   ├── gnss_timebase.py    # 授时时间基准
│   ├── gnss_track.py       # 带时间戳日志：解析 -> 轨迹索引 -> 按时刻查询
│   ├── nmea.py             # NMEA 0183 解析器（零第三方依赖）
│   ├── track_store.py      # 存储卡日志导入与查询
│   ├── metrics.py          # 训练产物只读解析（/api/v1/metrics）
│   ├── drawing.py          # 中文标签绘制
│   ├── image_io.py         # 图像编解码 / data URL
│   └── classes.py          # VisDrone 10 类元信息（中英文 + 颜色）
├── schemas/           # Pydantic 契约（前端对接依据）
│   └── common.py / detection.py / video.py
├── routers/           # 薄控制器
│   └── health.py meta.py detect.py video.py jobs.py files.py metrics.py track.py
├── static/            # 零依赖前端 SPA（挂在 /，详见 static/README.md）
├── native/            # Rust 动态库产物目录（不入库，见 native/README.md）
├── tests/             # pytest（demo 合约 + real 集成，详见 §9）
├── Dockerfile / docker-compose.yml / .dockerignore
├── requirements.txt / requirements-lock.txt / .env.example
└── README.md
```

设计借鉴：[tiangolo/full-stack-fastapi-template](https://github.com/tiangolo/full-stack-fastapi-template)
（分层 + DI + 类型安全配置）与 [roboflow/inference](https://github.com/roboflow/inference)
（ModelManager 模型注册 + X-Request-ID + 标准 CV API + app 工厂）。

---

## 3. 双模式（前端务必据此切换 UI）

后端启动时自动探测环境，进入两种模式之一，接口契约始终不变：

| 模式 | 触发条件 | `/detect` 行为 | `/video` 行为 |
|------|----------|----------------|---------------|
| `real` | 装了 `ultralytics` + 自定义模块已注册 + 找到权重 | 返回真实检测框 | 异步跑视频推理 |
| `demo` | 缺少 `ultralytics` / 权重 / 强制 `APP_FORCE_DEMO=true` | `mode:"demo"`、`detections:[]` + 提示文案 | `503 MODEL_NOT_READY` |

前端做法：每个响应都带 `"mode"` 字段，`GET /api/v1/status` 也返回 `"mode"`。
UI 应以 `mode` 决定：真实模式展示框；演示模式展示占位/演示数据（接口永不崩）。

---

## 4. 接口清单（全部挂载在 `/api/v1` 下，除探针）

### 4.1 健康检查 / 元信息

| 方法 | 路径 | 说明 | 响应 |
|------|------|------|------|
| GET | `/` | 前端页面（`server/static/index.html`，见 §8） | `text/html` |
| GET | `/info` | 服务信息 | `{project, version, docs, openapi, api_prefix, frontend, note}` |
| GET | `/healthz` | 存活探针（k8s liveness） | `{"status":"ok"}` |
| GET | `/health` | 健康检查（前端探测别名） | `{"status":"ok","service":"…"}` |
| GET | `/readyz` | 就绪探针（k8s readiness） | `{"status":"ok"}` |
| GET | `/api/v1/health` | `/health` 的带前缀别名（不进 OpenAPI） | `{"status":"ok"}` |
| GET | `/api/v1/status` | 运行状态总览 | `StatusResponse` |
| GET | `/api/v1/classes` | 检测类别（中英文+颜色） | `list[ClassInfo]` |
| GET | `/api/v1/beidou` | 北斗定位信息 | `BeidouInfo` |
| GET | `/api/v1/models` | 权重候选与加载情况 | `{mode, loaded, loaded_variant, backend, model_info, device, error, candidates, candidates_exist}` |

> `/` 归前端：服务信息已从 `/` 移到 `/info`。若把前端挂在根路径又保留 `/` 路由，
> 页面会被 JSON 路由抢先命中（返回 `application/json` 而非 `index.html`）。

`StatusResponse`
```json
{
  "mode": "real | demo",
  "device": "cpu | 0 | null",
  "model": {"weights": "…/best.pt", "device": "0", "cuda_name": "NVIDIA GeForce RTX 5060 Ti",
            "classes": 10, "loaded": true, "run": "visdrone_v4", "params": 17552134, "layers": 540},
  "classes": [ {"id":0,"name_en":"pedestrian","name_zh":"行人","color":"#32CD32"}, … ],
  "beidou": {"lat":28.169,"lon":112.944,"alt":50.0,"satellites":12,"real":false},
  "engine_available": true,
  "slicing_available": true,
  "message": null
}
```

> `model.run` = 权重所属训练产物目录名；`model.params` / `model.layers` 由直接统计已加载权重张量得到
> （不依赖训练侧记录），可用于与论文指标互校。

`ClassInfo`  `{ "id":int, "name_en":str, "name_zh":str, "color":"#RRGGBB" }`，共 10 类，顺序与训练/权重严格一致：`行人 人群 自行车 小汽车 厢式货车 卡车 三轮车 带棚三轮车 公交车 摩托车`。

### 4.2 图像检测

#### POST `/api/v1/detect`  （multipart 表单，浏览器/上传用）

表单字段：

| 字段 | 类型 | 默认 | 说明 |
|------|------|------|------|
| `file` | file |：| 图片文件（与 `image` 二选一） |
| `image` | string |：| 备用：base64 data URL |
| `conf` | float | `0.25` | 置信度阈值（前端滑块直接传此值） |
| `iou` | float | `0.45` | NMS IoU |
| `imgsz` | int | `640` | 推理尺寸 |
| `max_det` | int | `300` | 最大框数 |
| `slice` | bool | `false` | 启用切片推理（小目标利器） |
| `draw` | bool | `false` | 是否返回服务端绘制图（`annotated`） |
| `strict` | bool | `false` | `true` 时演示模式返回 `503` 而非降级 |
| `return_original` | bool | `false` | 是否回显原图（`original`） |
| `area_m2` | float |：| 画面实际覆盖面积（m²），用于算人群密度 |
| `meters_per_px` | float |：| 或比例尺（米/像素）；与 `area_m2` 二选一 |
| 人群密度覆盖项 | 见下 |：| `local_enabled` / `local_cols` / `local_rows` / `auto_gsd` / `person_width_m` / `min_gsd_boxes` / `gsd_bands` / `gsd_min_per_band` |

**人群密度请求级覆盖**（`/detect`、`/detect/json`、`/detect/batch`、`/video` 通用）

以上 8 个字段全部可选，键名与 `crowd.analyze` 的关键字参数一致。**不传或传 `null` 时沿用服务端全局配置**
（`APP_CROWD_*`），显式给出时只覆盖该次请求，例如临时把网格加密到 8×6、关掉自动 GSD：

```bash
curl -X POST http://127.0.0.1:8000/api/v1/detect \
  -F "file=@frame.jpg" -F "local_cols=8" -F "local_rows=6" -F "auto_gsd=false"
```

#### POST `/api/v1/detect/json`  （JSON body，程序化 / 摄像头逐帧用）

```json
{ "image": "data:image/jpeg;base64,....", "conf":0.25, "iou":0.45,
  "imgsz":640, "max_det":300, "slice":false, "draw":false,
  "strict":false, "return_original":false,
  "local_cols":8, "local_rows":6, "auto_gsd":false }
```

#### POST `/api/v1/detect/batch`  （多图，最多 16 张）

`files: file[]` + `conf,iou,imgsz,max_det,slice`（表单），人群密度覆盖项同样支持。
响应：`{ "count":int, "results":[ { "filename":str, ...DetectResponse } ] }`

`DetectResponse`（三个检测接口通用）
```json
{
  "mode": "real | demo",
  "width": 640, "height": 480,
  "detections": [
    {
      "class_id": 3,
      "name_en": "car",
      "name_zh": "小汽车",
      "conf": 0.87,
      "bbox": {"x1": 120.5, "y1": 80.0, "x2": 210.3, "y2": 160.2},
      "lon": 112.94401, "lat": 28.16899
    }
  ],
  "original": "data:image/jpeg;base64,.... | null",
  "annotated": "data:image/jpeg;base64,.... | null",
  "device": "cpu",
  "engine": "standard | slice | sahi | null",
  "beidou": {"lat":28.169,"lon":112.944,"alt":50.0,"satellites":12,"real":false},
  "message": null,
  "elapsed_ms": 366.1
}
```

> 注：`original` / `annotated` 仅在请求时显式 `return_original=true` / `draw=true` 才返回
> data URL（base64），否则为 `null`。前端若只想自己画框，拿 `detections[]` 即可，不必让后端画。

#### 人群密度与局部密度

`DetectResponse.crowd` 在传入 `area_m2` 或 `meters_per_px`（标定画面实际面积）时给出密度与分级；
未标定时只给人数和画面占比，不返回密度。

在人数统计之后，按网格计算局部密度并放在 `local` 字段，避免全局平均掩盖局部聚集：

```json
{
  "count": 8, "count_pedestrian": 8, "count_people": 0, "people_weight": 1.0,
  "area_m2": 100.0, "density": 0.08,
  "level": {"key": "normal", "zh": "正常", "alert": false},
  "occupancy_ratio": 0.0032, "calibrated": true, "thresholds": {"watch":1.0,"warn":2.0,"danger":4.0},
  "area_estimated": false, "perspective_corrected": false,
  "gsd_m_per_px": null, "gsd_near_m_per_px": null, "gsd_far_m_per_px": null,
  "gsd_quality": null, "gsd_n_boxes": null, "gsd_method": null, "gsd_height_m_per_px": null,
  "local": {
    "engine": "rust", "method": "foot_point_grid",
    "grid": {"cols": 4, "rows": 4}, "calibrated": true, "cell_area_m2": 6.25,
    "counts": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[8,0,0,0]],
    "densities": [[0,0,0,0],[0,0,0,0],[0,0,0,0],[1.28,0,0,0]],
    "total_weighted": 8.0, "count_pedestrian": 8, "count_people": 0, "peak_count": 8.0, "peak_density": 1.28,
    "peak_level": {"key": "watch", "zh": "关注", "alert": false},
    "peak_cell": {"row": 3, "col": 0, "count": 8.0, "density": 1.28,
                  "bbox_px": [0, 75, 25, 100]},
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

- `local.counts` / `local.densities`：按行优先的 `rows x cols` 网格，未标定时 `densities` 为 `null`。
- 每个人按 bbox 底边中点（落脚点）归格：`pedestrian(0)` 记 1，`people(1)` 记 `people_weight`。
- `risk_level` 取全局等级与局部峰值等级中较严重者，`risk_basis` 为 `global` 或 `local_peak`。
- 视频结果（`/jobs/{id}` 的 `result.stats.crowd`）另有 `peak_local_density`、`peak_local_level`、
  `local_alert_frames`、`series_local_density` 等局部峰值统计。
- 计算优先调用 `server/native/` 下的 Rust 动态库（源码见 `rust_density/`），
  找不到时回退到 Python 实现，结果一致。
- 面积来源优先级：`area_m2` > `meters_per_px` > 北斗侧实测 GSD > 行人框尺寸自动估算。
  估算用 pedestrian 框宽度中位数 ÷ 参考肩宽（0.45 m）反推 GSD（宽高比异常的框不参与，避免只露头/遮挡框带偏）；
  宽度 < 1px 不可靠时改用身高先验（1.65 m ÷ 框高中位数）兜底，`gsd_method` 为 `width` / `height`。
  结果带 `area_estimated` / `gsd_m_per_px` / `gsd_quality` / `gsd_n_boxes` / `gsd_height_m_per_px` 字段，
  `message` 会注明"非实测"；`people` 多人框与不足 `gsd_n_boxes` 下限时不参与估算。
- 斜拍/梯形画面：上下比例尺不同时，会按横带分别估算 GSD 并线性拟合出 mpp(y)，
  每行网格用各自的地面面积（`row_areas`），结果带 `perspective_corrected` /
  `gsd_near_m_per_px`（近）/ `gsd_far_m_per_px`（远）；近/远比值超出 [1.05, 8]
  或带数据不足时回退整幅中位数，不强行校正。

### 4.3 视频检测（异步任务）

| 方法 | 路径 | 说明 |
|------|------|------|
| POST | `/api/v1/video` | 提交视频，立即 `202` + `job_id` |
| GET | `/api/v1/jobs?limit=20` | 列出近期任务 |
| GET | `/api/v1/jobs/{job_id}` | 查询任务状态/结果 |
| GET | `/api/v1/files/{job_id}/{filename}` | 获取结果视频文件 |

提交流程
1. `POST /api/v1/video`（表单：`file` 视频，`conf,iou,imgsz,max_det,slice`，
   以及 `area_m2`/`meters_per_px` 与人群密度请求级覆盖项）-> `202`：
   ```json
   { "job_id":"a1b2c3d4e5f6", "status":"queued",
     "status_url":"/api/v1/jobs/a1b2c3d4e5f6",
     "message":"已加入队列，轮询 status_url 获取进度与结果" }
   ```
   - 若 `APP_ENABLE_AUTH=true`，需带请求头 `X-API-Key: <APP_API_KEY>`。
   - 演示模式下返回 `503 MODEL_NOT_READY`（不支持视频推理）。
   - `slice=true` 会对**每一帧**走切片推理（小目标更稳，但耗时显著上升）；
     是否真正生效受 `APP_SLICE_ENABLED` 控制，结果 `stats.slice` 会如实回报。
2. 前端轮询 `GET /api/v1/jobs/{job_id}`，直至 `status:"completed"`：
   ```json
   {
     "job_id":"a1b2c3d4e5f6", "status":"completed",
     "created_at":"2026-09-13T12:00:00", "updated_at":"2026-09-13T12:01:30",
     "params":{"conf":0.25,"iou":0.45,"imgsz":640,"max_det":300,"slice":false},
     "progress":{"done":300,"total":300},
     "result":{
        "video_url":"/api/v1/files/a1b2c3d4e5f6/result_a1b2c3d4e5f6.mp4",
        "stats":{"total":1234,"frames":300,"readback_frames":300,"avg_per_frame":4.11,
                 "max_per_frame":12,"class_count":[10,3,0,120,5,1,0,0,7,2],
                 "fps":30.0,"size":[1280,720],"codec":"h264",
                 "requested_codec":"avc1","bytes":12345678},
        "codec":"h264", "container":".mp4"
     },
     "error":null
   }
   ```
   `status` 取值：`queued -> processing -> completed | failed`。
   `progress.total` 由推理侧从视频容器读出（`CAP_PROP_FRAME_COUNT`），不是上传时的预估值。
3. 结果视频用 `result.video_url` 直接 `<video src=...>` 播放（`/files/...` 接口返回文件流）。

结果文件的两个硬性约定

| 约定 | 原因 |
|------|------|
| 文件名固定为 `result_<job>.<ext>`，绝不与上传件 `input.<ext>` 同名 | 早期实现让 ultralytics 用 `save=True` 写到输入同目录，它见目录已存在就自增成 `<job>-2/`，于是任务目录里只剩上传的原片，glob 一把抓回原片当结果，表现为"结果视频和输入字节数一模一样"，静默且极难查 |
| 逐帧自己控读写（cv2 `VideoCapture`/`VideoWriter`），不再用 ultralytics 的 `save=True` | 同上；顺带可以按帧回调进度、逐帧画中文标签 |

编码器：先探测、写完再回读校验

```
APP_VIDEO_CODEC=avc1    # 候选表 avc1(->H.264) > mp4v > XVID
```
1. 探测：进程内先写 3 帧 128×128 小样并回读，通过才排进候选（结果按 fourcc 缓存）。
   不能只看 `VideoWriter.isOpened()`，OpenH264 缺失时它返回 `True` 却写出 1KB 坏文件。
2. 回读校验：整片写完后再数一遍可解码帧数，`readback_frames` 与 `frames` 不符就换下一个编码器。
3. 报真实编码：`codec` 取回读到的 fourcc，不是请求值，OpenCV 遇到不认识的 fourcc
   会静默替换成默认编码器，照单汇报等于对外撒谎（`requested_codec` 单独保留请求值）。

> Windows 中文路径坑（本机实测）：`avc1` 在含非 ASCII 字符的路径上 `isOpened()` 直接返回
> `False`，而 `mp4v`/`XVID` 走另一条 FFmpeg 分支却正常。本项目目录常带中文，不处理就会被
> 静默降级成 mp4v（FMP4，浏览器播不了）。处理办法：目标路径含非 ASCII 时，先写到
> 全 ASCII 临时路径（目录名和文件名都要 ASCII，中文文件名会被 OpenCV 按 ANSI 落盘成乱码，
> 导致 `Path.exists()` 为 False 而 cv2 自己还能读到），校验通过后再 `shutil.move` 到最终位置。
> >另外：输出体积偏大（720p/30fps 约 26 Mbps，21 秒 -> 约 70 MB）。OpenCV 没有暴露码率/CRF 控制
> （实测 `VIDEOWRITER_PROP_QUALITY` 各档体积完全一致），要压体积只能外接 `ffmpeg` 重编码。

任务库（`output/jobs.json`）有界与原子写

| 机制 | 配置 | 说明 |
|------|------|------|
| 条数上限 | `APP_JOB_MAX_ITEMS`（默认 200） | 超出时按创建时间淘汰最旧的**已结束**任务；排队中 / 进行中的任务永不淘汰 |
| 时间过期 | `APP_JOB_TTL_HOURS`（默认 72，0 关闭） | 已完成 / 失败任务超过保留时长后淘汰 |
| 连带清理 | `APP_JOB_PRUNE_OUTPUT`（默认 false） | 淘汰任务时是否一并删除其输出目录；默认只清任务记录、保留结果视频 |
| 原子写 | — | 先写 `jobs.json.tmp` 再 `replace`，进程中途崩溃不会把任务库写成半个 JSON |

淘汰在每次落盘前执行，因此任务库与 `jobs.json` 体积长期有界，不会因任务累积而越写越慢。

视频性能：跳帧复用与并发限流

| 配置 | 默认 | 说明 |
|------|------|------|
| `APP_VIDEO_FRAME_STRIDE` | 1 | 每 N 帧推理一次（1=逐帧，行为不变）；>1 时中间帧复用上一次检测框，静态/慢变场景省 GPU。`stats.inferred_frames` 记录实际推理次数，`stats.frame_stride` 回显步长 |
| `APP_VIDEO_TRACK_REUSE` | true | 跳帧时中间帧是否复用上次检测框；false 则中间帧不画框 |
| `APP_VIDEO_MAX_CONCURRENT` | 1 | 同时处理的视频任务数上限；超出的任务保持 `queued` 排队，拿到槽位才置 `processing` |

> 跳帧时 `stats.total` 与 `class_count` 只按推理帧累加（避免同一检测重复计数）；
> 人群密度曲线仍逐帧写入（中间帧用复用框计算），不影响曲线连续性。

### 4.4 训练指标（论文数据直出）

把「已加载权重」所属训练产物目录只读解析出来，供前端展示真实收敛曲线与消融对比，前端不再硬编码任何指标，模型换了指标就跟着换。

| 方法 | 路径 | 说明 |
|------|------|------|
| GET | `/api/v1/metrics` | 已加载权重对应 run 的指标快照 |
| GET | `/api/v1/metrics/runs` | 列出各训练根目录下所有可用 run（含 best mAP50） |
| GET | `/api/v1/metrics/artifact/{name}` | 训练配图原图（`results.png` / `BoxPR_curve.png` / 混淆矩阵…） |

数据来源（全部只读，绝不改写训练产物）

| 文件 | 用途 |
|------|------|
| `<run>/results.csv` | 逐 epoch 指标（ultralytics 官方列名） |
| `<run>/args.yaml` | 本次超参（白名单字段） |
| `<runs_root>/对比_*.txt` | 多版本消融对比表（可选，自动探测） |

`/api/v1/metrics` 响应（以 `visdrone_v4` 为例）
```json
{
  "available": true, "run": "visdrone_v4",
  "run_dir": "C:\\yolo_runs\\train\\visdrone_v4",
  "weights": "C:\\yolo_runs\\train\\visdrone_v4\\weights\\best.pt", "weights_mb": 34.0,
  "epochs": 117, "params": 17552134, "layers": 540,
  "best": {"epoch": 74, "mAP50": 0.44573, "mAP50_95": 0.24666, "precision": 0.55813, "recall": 0.43154},
  "last": {"epoch": 117, "mAP50": 0.43432, "…": "…"},
  "curves": {"epoch":[…117], "mAP50":[…], "mAP50_95":[…], "precision":[…], "recall":[…],
             "box_loss":[…], "cls_loss":[…], "dfl_loss":[…], "lr0":[…]},
  "args": {"model":"yolov8m_visdrone_slimneck_nop5.yaml", "epochs":150, "batch":4, "imgsz":640,
           "optimizer":"AdamW", "lr0":0.0005, "seed":42, "device":"0", "copy_paste":0.3, "…":"…"},
  "artifacts": [{"name":"results.png","url":"/api/v1/metrics/artifact/results.png"}, "…10 张"],
  "comparison": {
    "name": "对比_v1_v4.txt",
    "items": [
      {"name":"v1 基线 (DualConv, 4尺度)","mAP50":0.4563,"mAP50_95":0.2475,
       "precision":0.593,"recall":0.4404,"params":24892928},
      {"name":"v4 推荐 (Slim-Neck + 剪P5, 3尺度)","mAP50":0.4457,"mAP50_95":0.2467,
       "precision":0.575,"recall":0.4327,"params":17552134}
    ],
    "notes": ["v1：best mAP50 第 76 epoch", "v4：best mAP50 第 74 epoch",
              "mAP50 -0.0105  (-1.05 pp)", "参数量 -29.5%   (24,892,928 -> 17,552,134)",
              " 两组轮数不一致，对比不严谨，建议同轮数重跑"]
  },
  "runs": [{"name":"visdrone_v1","epochs":118,"best_mAP50":0.45627,"has_weights":true}, "…"]
}
```

要点
- `best` 按 mAP50 最大值取，与 ultralytics 判定 `best.pt` 的口径一致（v4 = 第 74 epoch）。
- `params` 来自已加载权重的张量统计，与 `对比_v1_v4.txt` 的 `17,552,134` 完全吻合，可交叉验证。
- 权重不在标准产物目录（如手放的单文件）时 `available:false` 并给出 `reason`，接口不报错。
- `artifact` 走文件名白名单 + 路径穿越校验，`../` 与不存在文件均返回 `404`。
- 结果带内存缓存（训练产物不会中途变化），`MetricsService.snapshot(force=True)` 可强制刷新。

### 4.5 运行指标与响应压缩

| 项 | 说明 |
|----|------|
| `GET /metrics` | Prometheus 文本格式（`text/plain; version=0.0.4`），零依赖。暴露 `bds_http_requests_total{method,path,status}` 与 `bds_http_request_duration_seconds_sum/_count{method,path,status}` |
| 标签基数 | `path` 取路由模板（如 `/status`、`/detect`、`/detect/json`），未匹配路由归一为 `other`，不含 job_id 等参数值 |
| 响应压缩 | 全局 `GZipMiddleware`：带 `Accept-Encoding: gzip` 时自动压缩静态 JS/CSS/HTML 与较大 JSON |

```bash
curl -s http://127.0.0.1:8000/metrics
```

---

## 5. 统一错误信封

所有错误（含校验失败、未捕获异常）都返回同一结构，便于前端统一拦截：

```json
{ "error": { "code": "MODEL_NOT_READY", "message": "推理引擎不可用：ultralytics 未安装", "details": null },
  "request_id": "a1b2c3..." }
```

每个响应（含错误）都带 `X-Request-ID` 响应头，可透传用于日志串联。

错误码 -> HTTP 状态

| code | HTTP | 含义 |
|------|------|------|
| `BAD_REQUEST` | 400 | 参数缺失/非法（如未上传文件） |
| `UNAUTHORIZED` | 401 | 缺少/无效 API Key（启用鉴权时） |
| `NOT_FOUND` | 404 | 任务或文件不存在 |
| `UNSUPPORTED_MEDIA` | 415 | 不支持的媒体类型 |
| `PAYLOAD_TOO_LARGE` | 413 | 图片/视频超过 `APP_MAX_UPLOAD_MB` / `APP_MAX_VIDEO_MB` |
| `MODEL_NOT_READY` | 503 | 演示模式不支持该操作（如视频推理） |
| `VALIDATION_ERROR` | 422 | 请求体/表单校验失败（`details` 含字段级错误） |
| `INTERNAL_ERROR` | 500 | 服务器内部错误 |
| `HTTP_<code>` | 其它 | 透传的 Starlette HTTP 异常 |

---

## 6. 配置（环境变量，前缀 `APP_`，可用 `.env`）

完整清单见 `server/.env.example`。常用项：

| 变量 | 默认 | 说明 |
|------|------|------|
| `APP_PORT` / `APP_HOST` | `8000` / `0.0.0.0` | 监听 |
| `APP_CORS_ORIGINS` | `*` | 前端域名白名单（生产请显式指定） |
| `APP_PRELOAD_MODEL` | `true` | 启动即加载权重（false=首次请求懒加载） |
| `APP_DEVICE` | `auto` | `auto\|cpu\|cuda\|0` |
| `APP_INFERENCE_CONCURRENCY` | `1` | GPU 建议 1（防 OOM）；CPU 可调大 |
| `APP_FORCE_DEMO` | `false` | `true`=强制演示模式（不加载模型，纯 UI 演示部署） |
| `APP_BEIDOU_LAT/LON/ALT/SATELLITES/REAL` | 长沙·岳麓 | 北斗演示坐标 |
| `APP_SLICE_ENABLED` / `SLICE_SIZE` / `SLICE_OVERLAP` / `SLICE_ENGINE` | `true`/`640`/`0.2`/`builtin` | 切片推理（小目标）；`builtin`=零依赖，`sahi`=需装 sahi |
| `APP_MAX_UPLOAD_MB` / `APP_MAX_VIDEO_MB` | `50` / `500` | 上传上限 |
| `APP_ENABLE_AUTH` / `APP_API_KEY` | `false` / `""` | 可选视频接口鉴权 |
| `APP_WEIGHTS` | 空 | 显式指定权重路径，优先级最高。训练产物不在标准位置时用它兜底 |
| `APP_RUNS_DIRS` | `C:/yolo_runs/train;<项目>/runs/train` | 训练产物根目录，多个用 `,` 或 `;` 分隔 |
| `APP_RUN_NAMES` | `visdrone_v4,visdrone_v3,visdrone_v2,visdrone_v1` | 正式 run 名（优先级从高到低） |
| `APP_FALLBACK_RUN_NAMES` | `smoke_v4,smoke_v4-2,gpu_check` | 兜底 run 名（冒烟/自检产物，仅当正式 run 全缺时才用） |
| `APP_METRICS_ENABLED` | `true` | 是否暴露 §4.4 训练指标接口 |
| `APP_METRICS_COMPARE_GLOB` | `对比_*.txt` | 消融对比文件名（相对 run 目录的上一级） |
| `APP_VIDEO_CODEC` | `avc1` | 视频输出首选编码器：`avc1`(->H.264，浏览器可播)｜`mp4v`｜`XVID`。不可用会自动降级，见 §4.3 |
| `APP_VIDEO_FRAME_STRIDE` / `TRACK_REUSE` / `MAX_CONCURRENT` | `1`/`true`/`1` | 视频跳帧复用与并发限流（见 §4.3） |
| `APP_JOB_MAX_ITEMS` / `TTL_HOURS` / `PRUNE_OUTPUT` | `200`/`72`/`false` | 任务库上限 / 过期时长 / 是否连带删输出目录（见 §4.3） |
| `APP_CROWD_ENABLED` | `true` | 是否启用人群密度分析 |
| `APP_CROWD_PEOPLE_WEIGHT` | `1.0` | `people`（密集人群）类每框折算人数 |
| `APP_CROWD_WATCH/WARN/DANGER` | `1.0/2.0/4.0` | 密度分级阈值（人/m²） |
| `APP_CROWD_LOCAL_ENABLED` | `true` | 是否在人数统计后计算局部密度网格（Rust） |
| `APP_CROWD_LOCAL_GRID_COLS/ROWS` | `4/4` | 局部网格列数 / 行数 |
| `APP_CROWD_LOCAL_SMOOTH_ALPHA` | `0.35` | 视频局部密度网格 EMA 平滑系数 |
| `APP_CROWD_LOCAL_CONFIRM_FRAMES/RELEASE_FRAMES` | `3/5` | 局部告警连续触发 / 解除帧数 |
| `APP_CROWD_CHECKPOINT_FRAMES` | `300` | 视频处理中间统计落盘间隔（帧） |
| `APP_CROWD_AUTO_GSD` | `true` | 未标定时按行人框尺寸自动估算比例尺（GSD） |
| `APP_CROWD_PERSON_WIDTH_M` | `0.45` | 行人参考身宽（米），用于 GSD 估算（宽高比异常框不参与） |
| `APP_CROWD_PERSON_HEIGHT_M` | `1.65` | 身高先验（米）：框宽不足 1px 时兜底估算 GSD |
| `APP_CROWD_AUTO_GSD_MIN_BOXES` | `8` | 自动估算所需的最少行人框数 |
| `APP_CROWD_AUTO_GSD_BANDS` / `MIN_PER_BAND` | `16/3` | 按行估算 GSD 的横带数与每带最少行人框数 |

权重解析顺序（`weights_candidates`）

```
APP_WEIGHTS（若设置，可为 .pt / .onnx / .engine）
-> 对 RUN_NAMES 中的每个名字，遍历 RUNS_DIRS 各根目录：
     <根>/<run名>/weights/best.pt                               （始终列入，优先）
     <根>/<run名>/weights/best.onnx | best.engine               （存在时追加）
     <根>/<run名>/weights/export/best.onnx | best.engine        （存在时追加，导出脚本默认输出位置）
-> 再对 FALLBACK_RUN_NAMES 做同样遍历
```

取第一个存在的文件。`run 名` 在外层、根目录在内层，因此「正式 run 在任何根目录下的产物」
都优先于「兜底 run」，这修掉了一个静默错误：原先候选表里 `visdrone_v4` 指向项目内
不存在的 `runs/train/`，于是冒烟测试的玩具模型 `smoke_v4/weights/best.pt` 会被当作真实权重加载
（参数量与 mAP 全错，但接口一切正常，很难察觉）。

模型后端：按权重后缀判定 `backend`——`.pt` → `pytorch`，`.onnx` → `onnx`（ONNX Runtime），
`.engine`/`.trt` → `tensorrt`，`.xml` → `openvino`，`.tflite` → `tflite`。
`GET /api/v1/models` 与 `/api/v1/status` 的 `model.backend` / `model.format` 均会返回，
前端顶栏模型标签会额外显示后端标记（如 `best.onnx · ONNX`）；模型选择器可直接切换到导出的
ONNX / TensorRT 权重。导出方法见 `修正版代码/README.md` 的「模型导出（ONNX / TensorRT）」。

排查用：`GET /api/v1/models` 会返回全部候选与各自是否存在；`GET /api/v1/status` 的
`model.run` / `model.params` 可直接核对加载的是哪份权重（v4 = `17,552,134`）。

---

## 7. 前端对接要点

> 本后端为唯一前端对接入口，静态前端位于 `server/static/`。

| 约定 | 说明 |
|------|------|
| API 前缀 | 全部接口在 `/api/v1/` 下，如 `/api/v1/status`、`/api/v1/detect`、`/api/v1/video`、`/api/v1/jobs`、`/api/v1/files/{job_id}/{filename}` |
| 类别信息 | `GET /api/v1/classes` 返回 `ClassInfo[]`（每项含 `id,name_en,name_zh,color`） |
| 图片结果 | detect 响应 `original`/`annotated` 为 data URL（base64），仅 `return_original`/`draw` 时返回；视频结果仍用 `/files/...` URL |
| 错误结构 | 统一错误信封（§5） |
| 视频任务 | 异步：提交 -> `202` -> 轮询 `/jobs/{id}` |
| 检测入口 | `/detect` 收 multipart，`/detect/json` 收 JSON |

> JSON 检测必须打 `/detect/json`。把 `Content-Type: application/json` 的请求发到 `/detect`
> 会得到 `400 BAD_REQUEST`「请上传 file 或提供 image(base64)」，因为该端点的 `file`/`image`
> 是 `Form(...)`，JSON body 不会被解析。这个坑很隐蔽：请求确实到了后端、也确实返回了合法错误信封，
> 前端若只 toast 不细看就会表现为「点了推理没反应，还是旧结果」。

最小前端启动步骤
1. `GET /api/v1/status` -> 读 `mode`、`classes`、`beidou` 初始化界面。
2. 上传图片 -> `POST /api/v1/detect`（multipart，`draw=true` 可直接拿标注图，或自己用 `detections[].bbox` 画）。
3. dataURL / 摄像头帧 -> `POST /api/v1/detect/json`（JSON `{image, conf, iou, imgsz, max_det, slice}`）。
4. 置信度滑块 -> 直接传 `conf` 参数（后端已返回低阈值候选，前端过滤即可）。
5. 视频 -> `POST /api/v1/video` 拿到 `job_id` -> 轮询 `GET /api/v1/jobs/{job_id}` -> 用 `result.video_url` 播放。
6. 训练指标 -> `GET /api/v1/metrics`（§4.4），配图用 `/api/v1/metrics/artifact/{name}` 直出。

---

## 8. 部署

### 桌面应用 / PWA

- 首次使用先双击 `修正版代码/首次安装.bat`：自动创建项目内 `.venv` 并安装 `server/requirements.txt`（只需一次）。
- 之后双击 `修正版代码/启动应用.bat`：优先使用项目内 `.venv` 的 Python，自动启动后端并用独立应用窗口打开
  （优先 pywebview 原生窗口，其次 Edge/Chrome `--app` 模式，关闭窗口即停止服务）。
- 或在浏览器打开工作台后，点右下角「安装为应用」（PWA）：之后从开始菜单 / 桌面图标启动，
  以 standalone 模式运行。相关文件：`static/manifest.webmanifest`、`static/sw.js`、`static/icons/`。

- 健康检查：k8s 用 `GET /healthz`（liveness）与 `GET /readyz`（readiness）。
- 就绪判断：`/readyz` 在 lifespan 完成后即 200；是否真的 `real` 看 `/api/v1/status` 的 `mode`。
- 静态资源：前端（`server/static/`，零依赖 SPA）已挂载在根路径 `/`，与 API 同源发布。
  打开 `http://localhost:8000/` 即用，不需要另起静态服务器，也不涉及 CORS。
  挂载顺序很关键：`StaticFiles` 必须在所有 `include_router` 之后挂载，否则会抢先兜住 `/api/v1/*`。
- 生产建议：`APP_CORS_ORIGINS` 显式写前端域名；开启 `APP_ENABLE_AUTH` 保护视频接口；
  GPU 机器用 `cu128` 版 torch（`sm_120`/RTX 50 系必需）；`APP_WORKERS` 一般保持 1（推理有状态）。
  如需前后端分离部署，把 `server/static/` 交给 Nginx/CDN，后端只留 API 即可。

---

## 9. 自检 / 测试（后端质量门）

```bash
# 快速合约测试（强制演示模式，无需模型/权重，秒级）
APP_FORCE_DEMO=true pytest server/tests -q

# 完整测试（若有 ultralytics + 权重，会额外跑真实推理集成测试）
pytest server/tests -q
```

覆盖：健康检查、`/` 归前端、`/info`、探针别名、status/classes/beidou/models、
metrics 契约与配图路径穿越防护、detect 校验、演示降级、严格 503、
超限 413、任务 404、视频 503、geo_map + 绘制 + NMS 单元测试，以及真实模式下的
「注册表->推理->解析->绘制」全链路 + 训练指标自洽校验。

视频专项（`server/tests/test_video.py`）：编码器候选/探测/回读、`_read_fourcc` 报真实编码、
绘制函数（含顶部标签翻转、空检测原样返回、ASCII 临时目录），以及中文输出目录下的完整
端到端（帧数守恒 + 字节不同 + 抽帧确有改动 + 结果名非 `input.*`）。

测试文件与覆盖：

| 文件 | 覆盖 |
|------|------|
| `test_api.py` | 健康检查、`/` 归前端、`/info`、探针别名、status/classes/beidou/models 契约、detect 校验、演示降级、严格 503、超限 413、任务 404、视频 503 |
| `test_crowd.py` | 密度分级、局部网格、自动 GSD（宽高比过滤 / 身高先验）、斜拍透视校正、有界序列、EMA 与滞回 |
| `test_local_density.py` | Rust 与 Python 引擎一致性、`row_areas` 逐行面积、异常输入回退 |
| `test_video.py` | 编码器候选 / 探测 / 回读、`_read_fourcc`、绘制函数、跳帧复用、中文目录端到端 |
| `test_jobs.py` | 任务库原子写、上限与 TTL 淘汰、活跃任务保护、并发限流、slice / crowd 参数透传 |
| `test_inference_params.py` | 统一推理入口的切片回退、人群密度请求级覆盖、接口参数接受 |
| `test_model_registry.py` | 后端后缀判定、导出权重（onnx / engine）候选发现、/models 与 /status 字段 |
| `test_telemetry.py` | `/metrics` 计数与标签、gzip 压缩 |
| `test_gnss*.py` / `test_nmea.py` / `test_beidou_sms.py` / `test_track*.py` | 定位源、NMEA 解析、星座 / 精度 / 授时、短报文、存储卡轨迹 |
| `test_metrics_figures.py` / `test_figure_tool.py` / `test_real.py` | 训练指标解析、配图路径防护、真实模式全链路（需权重） |

本机实测：**396 passed**（演示模式；缺少 ultralytics / 权重 / VisDrone 原图时相关用例自动跳过，CI 上也能跑）。
另有 Rust `cargo test` 12 项、前端 JS 语法检查（`node --check`）。

---

## 10. 目录与文件清单

入口与配置

| 文件 | 作用 |
|------|------|
| `server/run.py` | 启动器（注册自定义模块 + uvicorn） |
| `server/main.py` | `create_app()` 工厂 / 生命周期 / 中间件（GZip、运行指标、关联 ID、CORS）/ 路由 / 前端挂载 |
| `server/desktop.py` | 桌面应用启动器（pywebview -> Edge/Chrome `--app` -> 默认浏览器） |
| `server/config.py` | 类型安全配置（`APP_` 前缀；含 `weights_candidates` 解析顺序） |
| `server/logging_setup.py` | 控制台 / 可选 JSON 日志，注入 request_id |

核心与业务服务

| 文件 | 作用 |
|------|------|
| `server/core/errors.py` | 统一异常体系 + 错误信封 |
| `server/core/security.py` | 可选 API Key 鉴权 |
| `server/core/deps.py` | 依赖注入（配置 / 单例服务 / 人群参数表单依赖） |
| `server/core/telemetry.py` | `/metrics` 运行指标（HTTP 请求计数与耗时） |
| `server/services/model_registry.py` | 模型注册表（双模式核心；后端判定 / 权重切换 / `run_dir` 探测） |
| `server/services/inference.py` | 推理（标准 / 内置切片 / sahi / 视频，跳帧复用、编码器探测与回读校验） |
| `server/services/crowd.py` | 人群密度分级、局部网格、自动 GSD 与斜拍透视校正 |
| `server/services/local_density.py` | 局部密度计算（Rust 动态库 + 等价 Python 回退） |
| `server/services/jobs.py` | 视频任务库（原子落盘、上限 / TTL 清理、并发信号量） |
| `server/services/beidou.py` / `beidou_sms.py` | 北斗定位服务 / 短报文编码 |
| `server/services/gnss*.py` / `nmea.py` | 定位源、星座、精度、授时、轨迹、NMEA 解析 |
| `server/services/track_store.py` | 存储卡日志导入与查询 |
| `server/services/metrics.py` | 训练产物只读解析（results.csv / args.yaml / 对比表 / 配图） |
| `server/services/drawing.py` / `image_io.py` / `classes.py` | 中文标签绘制 / 图像编解码 / 类别元信息 |

接口、前端与测试

| 文件 | 作用 |
|------|------|
| `server/routers/*` | HTTP 接口：health / meta / detect / video / jobs / files / metrics / track |
| `server/schemas/*` | 全部 Pydantic 契约（common / detection / video） |
| `server/static/*` | 零依赖前端 SPA（HTML / CSS / JS / PWA manifest / Service Worker / 图标） |
| `server/native/README.md` | Rust 动态库产物目录说明（编译产物不入库） |
| `server/tests/*` | pytest 合约 / 集成测试（清单见 §9） |

部署与依赖

| 文件 | 作用 |
|------|------|
| `server/Dockerfile` / `docker-compose.yml` / `.dockerignore` | 容器化（多阶段构建含 Rust 编译） |
| `server/requirements.txt` | 依赖声明（范围约束） |
| `server/requirements-lock.txt` | 已验证版本的锁定清单 |
| `server/.env.example` | 全部 `APP_*` 环境变量示例 |
