# local_density — 局部人群密度 Rust 核心

> 所属项目：**北斗 + 改进 YOLOv8m 小目标识别辅助系统**
> 用途：把「整帧人数 / 整帧面积」的全局密度，升级为**按网格的局部密度**，
> 在检测与人数统计完成之后执行，找出画面里的局部聚集热点。

## 为什么要局部密度

全局公式 `density = 全画面人数 / 全画面面积` 会把「角落挤成一团、其余地方空着」平均掉：
全局 0.08 人/m² 看着很安全，但角落那一格可能已经 1.28 人/m²。
本模块把画面切成 `cols × rows`（默认 4×4）个格子，逐格按 **落脚点**（bbox 底边中点）
归人、逐格算密度，取峰值格作为热点分级。

## 算法（与 `server/services/local_density.py` 的 Python 回退逐条一致）

1. 画面按 `cols × rows` 等分。
2. `pedestrian`(class 0) 权重 1.0；`people`(class 1) 权重 `people_weight`；其它类忽略。
3. 人落在哪个格：取 bbox 底边中点 `((x1+x2)/2, y2)`，按画面宽高归一后向下取整，越界钳制。
4. 每格密度 = 该格加权人数 / 格面积；格面积 = 画面面积 / 格数。
   未标定（`area_m2 <= 0`）时**不算密度**，只给局部人数（输出 `NaN`）。
5. 峰值格 = 人数最多的格；按阈值给等级：`<1 正常 | 1~2 关注 | 2~4 警戒 | ≥4 危险`。
6. 附加指标：`peak_over_mean = 峰值密度 / 全局平均密度`（≥1，越大越集中）、
   `peak_share = 峰值格人数 / 总人数`。

## 构建

需要 Rust（cargo）。在 `修正版代码/rust_density/` 下：

```bash
# 一键构建（推荐；自动处理 Windows 中文路径的链接问题，并把产物拷到 ../server/native/）
python build.py

# 或手动
cargo test
cargo build --release
```

> ⚠️ **Windows + 中文路径坑**：MinGW 的 `ld` 无法打开含中文的输出路径
> （`ld: cannot open output file ...`）。如果项目在中文目录下，请设置
> `CARGO_TARGET_DIR` 到纯 ASCII 目录再构建，例如：
> `set CARGO_TARGET_DIR=C:\rs_target && cargo build --release`
> `build.py` 已自动处理这一点。

产物：
- Windows：`local_density.dll`
- Linux：`liblocal_density.so`
- macOS：`liblocal_density.dylib`

复制到 `修正版代码/server/native/`（`build.py` 自动完成）。

## Python 侧如何调用

`server/services/local_density.py` 自动在 `server/native/` 与 `rust_density/target/{release,debug}/`
里查找动态库（也可用环境变量 `LOCAL_DENSITY_LIB` 显式指定）；找不到或加载失败时
自动回退到等价的纯 Python 实现，不影响功能。

已接入 `server/services/crowd.py` 的 `analyze()`：在统计完人数之后调用，
返回 `local` 字段如下：

```json
{
  "engine": "rust",
  "method": "foot_point_grid",
  "grid": {"cols": 4, "rows": 4},
  "calibrated": true,
  "cell_area_m2": 6.25,
  "counts": [[0,0,0,0], [0,0,0,0], [0,0,0,0], [8,0,0,0]],
  "densities": [[0,0,0,0], [0,0,0,0], [0,0,0,0], [1.28,0,0,0]],
  "total_weighted": 8.0,
  "count_pedestrian": 8,
  "count_people": 0,
  "peak_count": 8.0,
  "peak_density": 1.28,
  "peak_level": {"key": "watch", "zh": "关注", "alert": false},
  "peak_cell": {"row": 3, "col": 0, "count": 8.0, "density": 1.28,
                "bbox_px": [0, 75, 25, 100]},
  "peak_share": 1.0,
  "global_density": 0.08,
  "concentration": 16.0,
  "occupied_cells": 1,
  "total_cells": 16,
  "thresholds": {"watch": 1.0, "warn": 2.0, "danger": 4.0},
  "message": null
}
```

同时 `crowd.analyze()` 还会给出 `risk_level` / `risk_basis` / `alert`：
全局等级与局部峰值等级取更严重者，`risk_basis` 标明是 `global` 还是 `local_peak`。

视频逐帧路径会在 `FrameSeries` 里累计 `peak_local_density`、`peak_local_level`、
`local_alert_frames` 与 `series_local_density` 曲线。

## 性能（本机实测，Python 3.10 + NumPy 2.2，单线程）

调用 `local_density(..., engine="rust")`（含 ctypes 与结果组装）：

| 输入形式 | 每帧框数 | Python 回退 | Rust | 加速比 |
|---|---:|---:|---:|---:|
| ndarray(N,6) | 300 | ~338 µs | ~25 µs | ~13× |
| ndarray(N,6) | 1000 | ~1596 µs | ~73 µs | ~22× |
| 视频真实路径（list of tuples） | 300 | ~170 µs | ~80 µs | ~2× |

视频路径的 `boxes` 是 list of tuples，每帧 `np.asarray` 转换约占 Rust 路径一半开销，
因此加速比按 2× 计更贴近实际；但绝对开销都在 **0.1 ms/帧以内**。
整个 `crowd.analyze`（300 框）约 135 µs/帧（不启用局部时约 58 µs），
相对 30fps（33ms）预算 <0.5%，主要耗时仍在 YOLO 推理。

## 单元测试

```bash
cd 修正版代码/rust_density
cargo test
```

覆盖：落脚点归格、越界钳制、格面积换算、局部峰值/分级、未标定 NaN、`people_weight`、
空输入、其它类别忽略、C ABI 往返与空指针/非法网格防护。

## C ABI 速查

```c
int local_density_compute(
    const double *boxes,   // n_boxes * 6: x1,y1,x2,y2,class_id,conf
    size_t n_boxes,
    double width, double height,
    uint32_t cols, uint32_t rows,
    double area_m2,        // <=0 或 NaN 表示未标定
    double people_weight,
    double watch, double warn, double danger,
    double *out_counts,    // cols*rows
    double *out_densities, // cols*rows（未标定为 NaN）
    double *out_stats,     // 16 个 double，见 src/lib.rs 的 STAT_* 常量
);
```

返回 `0` 成功，`-1` 空指针，`-2` 网格非法；`local_density_abi_version()` 返回 `1`。
