# 前端工作台 设计说明与接口约定

面向“基于改进 YOLOv8m 与北斗定位的人群密度监测与踩踏预警系统”的 Web 前端。无运行时依赖，无 CDN 与构建步骤，可离线运行；图表、星图与画布标注由原生 SVG 与 Canvas 实现。

```
server/static/
├── index.html              单页应用骨架（含图标定义）
├── assets/css/app.css      样式：设计令牌、组件与视图
├── assets/js/core.js       工具、状态管理、接口适配、演示场景生成
├── assets/js/visual.js     画布标注、SVG 图表、北斗星空图
└── assets/js/app.js        视图路由、交互、快捷键与各视图逻辑
```

## 1 运行方式

### 1.1 独立预览（不依赖后端）

```bash
cd server/static
python -m http.server 8777
# 打开 http://127.0.0.1:8777
```

页面进入离线演示模式，加载程序生成的航拍场景及对应检测结果，各项交互、图表与北斗视图可用。也可直接用浏览器打开 `index.html`。

### 1.2 由后端挂载（当前默认方式）

`server/main.py` 将本目录挂载在根路径 `/`（`StaticFiles(directory=..., html=True)`），启动后端后访问 `http://localhost:8000/` 即可，不需要独立静态服务器与跨域配置。

注意事项：

```python
# 1) 挂载必须在所有 include_router 之后， "/" 会匹配所有未命中的路径。
# 2) 服务信息接口不能占用 "/"，否则页面请求会返回 JSON。当前该接口位于 "/info"。
app.mount("/", StaticFiles(directory=str(STATIC_DIR), html=True), name="static")
```

前后端分离部署时，将本目录交给 Nginx 或 CDN，在“设置 - 后端连接 - API 基址”填写后端地址。

## 2 后端接口约定

前端内置适配层，按候选路径探测后端并自动兼容新、旧两种接口形式：

| 形态 | 前缀 | 说明 |
|---|---|---|
| FastAPI（当前后端） | `/api/v1` | 首选 |
| 旧版 Flask | `/api` | 兼容回退 |

探测顺序：`/api/v1/status`、`/api/status`、`/status`。

### 2.1 使用的端点

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/v1/status` | 系统状态 |
| GET | `/api/v1/health` | 健康检查（可选） |
| POST | `/api/v1/detect` | 图像检测，multipart（`file` 字段） |
| POST | `/api/v1/detect/json` | 图像检测，JSON（`{image: dataURL}`） |
| GET | `/api/v1/metrics` | 训练指标 |
| GET | `/api/v1/metrics/artifact/{name}` | 训练配图 |
| POST | `/api/v1/video` | 提交视频任务 |
| GET | `/api/v1/jobs` | 任务列表 |
| GET | `/api/v1/jobs/{job_id}` | 查询任务 |
| GET | `/api/v1/files/{job_id}/{filename}` | 获取结果文件 |
| GET | `/api/v1/models` | 权重候选与加载情况 |
| POST | `/api/v1/models/switch` | 切换权重 |
| GET | `/api/v1/beidou` | 北斗定位信息 |
| GET / POST | `/api/v1/track` 系列 | 存储卡日志轨迹（导入、查询、对齐） |

multipart 与 JSON 为两个独立端点。JSON 请求发送到 `/detect` 会返回 `400 BAD_REQUEST`（该端点的 `file` 与 `image` 为表单字段）。前端按输入类型分流：`File` 或 `Blob` 使用 `/detect`，dataURL 使用 `/detect/json`。

### 2.2 `GET /api/v1/status`

与 `server/schemas/detection.py::StatusResponse` 一致：

```json
{
  "mode": "real",
  "device": "0",
  "model": {"weights": ".../best.pt", "backend": "pytorch", "device": "0",
            "cuda_name": "RTX 4060", "classes": 10, "loaded": true},
  "classes": [{"id": 0, "name_en": "pedestrian", "name_zh": "行人", "color": "#32CD32"}],
  "beidou": {"lat": 28.169, "lon": 112.944, "alt": 50.0, "satellites": 12, "real": false},
  "engine_available": true,
  "slicing_available": true,
  "message": null
}
```

旧版扁平结构（`classes_zh`、`classes_en`、`class_colors`）同样被识别。

### 2.3 `POST /api/v1/detect`

与 `DetectResponse` 一致：

```json
{
  "mode": "real", "width": 1600, "height": 1100,
  "detections": [
    {"class_id": 3, "name_en": "car", "name_zh": "小汽车", "conf": 0.91,
     "bbox": {"x1": 120.5, "y1": 430.0, "x2": 154.5, "y2": 448.0},
     "lon": 112.9441, "lat": 28.1692}
  ],
  "original": "data:image/jpeg;base64,...",
  "annotated": null,
  "device": "0", "engine": "standard",
  "beidou": {"lat": 28.169, "lon": 112.944, "alt": 50.0, "satellites": 12, "real": false},
  "elapsed_ms": 42.7
}
```

约定：

- 后端按低阈值（建议 0.05）返回候选框，前端用滑块实时过滤，不重新推理。
- 请求 `original` 时前端自行绘制标注，不依赖服务端 `annotated`。
- 类别配色为界面层设置，与 `classes[].color` 独立（“设置 - 类别配色”提供三套方案）。

### 2.4 错误结构

```json
{"error": {"code": "MODEL_NOT_READY", "message": "推理引擎不可用：ultralytics 未安装", "details": null},
 "request_id": "a1b2c3"}
```

前端读取 `error.message` 展示；`request_id` 显示在底部状态栏，用于与后端日志对应。

### 2.5 视频任务

- 异步（当前后端）：返回 `{job_id, status, status_url}`，前端轮询任务状态，在“任务”视图显示进度与结果视频。
- 同步（旧接口）：返回 `{video_url, stats}`，前端直接展示结果。

## 3 设计系统

### 3.1 参考来源

| 项目 | 借鉴内容 |
|---|---|
| shadcn/ui | 令牌驱动的中性色板、圆角梯度、焦点环 |
| Vercel Geist | 单色精度、1px 边框、等宽数字 |
| Linear | 深色表面层次、命令面板、键盘优先、150 至 300 ms 动效 |
| Radix / Base UI | 完整的交互状态（hover、active、focus、disabled、aria） |
| Tremor / Grafana | 数据磁贴、迷你趋势线、KPI 卡片 |
| supervision | 画布标注样式：角标式检测框、标签、置信度条 |
| Tailwind CSS | 4px 间距栅格 |

### 3.2 设计取舍

- 毛玻璃效果仅用于命令面板、Toast 等浮层；主体界面通过层级与细线建立结构。
- 面板贴合布局，以 1px 分割线分区。
- 画布自绘：检测框采用四角加粗加细边框与置信度条，标签带指向三角，减少对画面的遮挡。
- 明暗双主题：深色为默认，浅色用于投影与打印；10 类配色在浅色主题下切换为对比度更高的色阶。
- 计数、坐标、耗时使用 `font-variant-numeric: tabular-nums`，避免数值变化时抖动。

### 3.3 设计令牌

```
间距   4 / 8 / 12 / 16 / 20 / 24 / 32 px
圆角   5 / 7 / 9 / 12 / 16 / full
动效   120ms（微）· 190ms（常规）· 300ms（入场），ease-out
强调色 深色 #4D9EFF / 浅色 #1D6FE0（北斗域辅色 #8B7CFF）
语义色 ok / warn / danger / info
```

## 4 功能

检测台：

- 输入源：图片（批量）、视频（异步任务）、摄像头（逐帧）。
- 拖拽上传、队列管理、缩略图切换。
- 参数：置信度、IoU、输入尺寸、最大目标数、切片推理。
- 舞台：滚轮缩放、拖拽平移、双击聚焦目标、适应窗口、实际像素。
- 显示开关：检测框、类别标签、序号、置信度条、目标遮罩、原图对比、参考栅格。
- 结果面板：KPI 磁贴、类别分布（可点击隐藏类别）、可搜索排序的检测列表、选中目标详情（含经纬度与本地 ENU 坐标）。
- 导出：JSON、CSV、合成标注 PNG。

任务：视频任务列表、进度条、统计信息、结果视频播放与下载。

分析：累计帧数、检出数、平均置信度、P95 耗时；类别环形图、检出量条形图、耗时趋势线、置信度直方图、类别明细表（会话数据保存在本机）。

北斗定位：经纬度、海拔、可见卫星数；卫星星空图（方位角与高度角极坐标，按 BDS、GPS、GAL、GLO 分系统着色）；目标 ENU 本地坐标散布图；目标定位明细表。

设置：主题、类别配色（柔和、鲜明、单色）、界面密度、动效开关；API 基址与连接测试；推理默认值；会话数据导出与清空。

设置 - 训练成果（数据来自 `/api/v1/metrics`，前端不存储指标数值）：

- KPI 磁贴：最佳 mAP50（含 best epoch）、mAP50-95（含 P 与 R）、参数量、训练轮数（含计划轮数）。
- 收敛曲线：`mAP50`、`mAP50-95`、`precision`、`recall` 四条折线，横轴为 epoch，标注 mAP50 峰值轮次。
- 消融对比：解析 `对比_*.txt` 得到的变体表（高亮当前 run），附结论与风险提示。
- 训练配图：`results.png`、PR 与 F1 曲线、混淆矩阵、`labels.jpg` 缩略图，可放大查看。
- 来源信息：run 目录、权重路径、结构 yaml、imgsz、batch、optimizer、lr0。

模型或训练产物更换后，上述内容随权重所属训练目录自动变化。

通用：命令面板（`Ctrl/⌘ K`）、Toast 通知、快捷键、离线演示模式。

## 5 快捷键

| 分组 | 操作 | 键 |
|---|---|---|
| 全局 | 命令面板 | `Ctrl/⌘ K` |
| | 快捷键帮助 | `?` |
| | 切换主题 | `D` |
| | 切换视图 | `Alt 1` 至 `Alt 5` |
| 检测台 | 开始或重新推理 | `R` |
| | 切换输入源 | `1` `2` `3` |
| | 适应窗口 / 实际像素 | `F` / `Shift 1` |
| | 放大 / 缩小 | `+` / `-` |
| | 框 / 标签 / 序号 | `B` / `L` / `N` |
| | 置信度条 / 遮罩 / 栅格 | `C` / `M` / `G` |
| | 原图对比 | `V` |
| | 列表上下移动选中 | `↑` `↓` |
| 上传 | 打开文件选择 / 载入演示 | `O` / `Shift D` |

## 6 可定制项

| 内容 | 位置 |
|---|---|
| 类别名称与颜色 | `core.js` 的 `BDS.CLASSES`、`BDS.PALETTES` |
| 主题色、间距、圆角 | `app.css` 的 `:root` 令牌 |
| 后端路径 | `core.js` 的 `Api.PATHS` |
| 演示场景 | `core.js` 的 `BDS.Demo.build()` |
| 新增视图 | `index.html` 添加 `<section class="view" id="view-x">`，`app.js` 的 `VIEWS` 数组登记 |
| 图表样式 | `visual.js` 的 `BDS.Charts`（`donut`、`hbar`、`sparkline`、`histogram`、`curve`）；北斗使用 `BDS.Beidou`（`skyplot`、`scatter`） |
| 训练成果卡片 | `app.js` 的 `Train` 模块，字段来自 `/api/v1/metrics` |

`Charts.curve(host, series, opts)` 为多序列折线图，支持小数刻度（`fmt`）、指定值域（`yMin`、`yMax`）、epoch 横轴、图例与 best 峰值标注。`sparkline` 仅绘制整数刻度，不适用于 mAP 等小数序列。

## 7 已知边界

- 离线演示模式的检测框为前端预置数据，界面已标注；连接后端后自动切换为真实推理。
- 视频结果播放取决于浏览器对编码格式的支持，服务端默认输出 H.264 MP4。
- 北斗坐标为示意映射（画面中心对应基准坐标加像素偏移），接入相机内参与真实北斗读数后可做严格标定。

### 响应式断点

| 断点 | 变化 |
|---|---|
| ≤1420px | 左右栏宽度收窄（278 / 318） |
| ≤1240px | 左右栏进一步收窄（258 / 296），顶栏副标题隐藏 |
| ≤1080px | 右栏转为右侧抽屉；北斗与任务视图改为单列 |
| ≤900px | 左栏转为左侧抽屉；顶栏搜索框收为图标；KPI 磁贴改为 2×2 |
| ≤700px | 隐藏左侧图标栏，主区与设置项改为单列 |

抽屉可用 `Esc` 依次关闭；跨断点缩放窗口时自动复位抽屉状态。窄屏下（实测 660px）工具栏按钮全部保留。

## 8 人群密度界面与桌面化

- 右侧“人群密度”面板显示局部峰值、热点格与比例尺（透视画面显示近、远比例尺）。
- 画布可叠加局部密度热力图与热点虚线框，开关位于人群面板内（默认开启）。
- 未填写面积时后端按行人框尺寸自动估算 GSD，结果标注估算状态与可信度；斜拍画面自动按行做透视校正。
- 热力图采用离屏低分辨率绘制、双线性放大与模糊叠加，格间平滑过渡。
- 未连接后端时每 3 秒自动重连，服务就绪后自动刷新进入在线模式。
- 顶栏模型标签在后端非 PyTorch 时追加后端标记（如 `best.onnx · ONNX`）。
- PWA：右下角“安装为应用”；独立窗口运行使用 `src/启动应用.bat`。
