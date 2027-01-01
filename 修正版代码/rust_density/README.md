# local_density

局部人群密度计算库（Rust cdylib），供 `server/services/local_density.py` 通过 ctypes 调用。

## 算法

- 画面按 `cols x rows` 网格均分，默认 4x4。
- `pedestrian`(class 0) 权重 1.0，`people`(class 1) 权重 `people_weight`，其它类别忽略。
- 归格使用 bbox 底边中点 `((x1+x2)/2, y2)`，越界时钳到边界格。
- 每格密度 = 该格加权人数 / 格面积（画面面积 / 格数）。
  `area_m2 <= 0` 表示未标定，此时密度输出 NaN，只保留人数。
- 峰值格取密度最大的格（均匀面积下即人数最多）。阈值分级：`< watch` normal，`< warn` watch，
  `< danger` warn，`>= danger` danger。
- 透视（斜拍）校正：传入 `row_areas`（每行网格整行的地面面积，m²）时，
  单元格面积 = `row_areas[r] / cols`，各行用各自的面积算密度；
  `row_areas` 含 NaN / <=0 视为未标定（密度 NaN，只给人数）。
- 另外输出 `peak_over_mean`（峰值密度 / 全局平均密度）和 `peak_share`（峰值格人数 / 总人数）。

## 构建

需要 cargo。

```bash
cd 修正版代码/rust_density
python build.py            # 加 --test 会先跑 cargo test
```

`build.py` 执行 `cargo build --release`，并把产物复制到 `../server/native/`
（Windows 为 `local_density.dll`，Linux 为 `liblocal_density.so`，macOS 为 `liblocal_density.dylib`）。

Windows 下如果项目目录含中文，MinGW ld 可能无法创建输出文件。
`build.py` 会把 `CARGO_TARGET_DIR` 指到纯 ASCII 目录，手动构建时可同样处理：

```bat
set CARGO_TARGET_DIR=C:\rs_target
cargo build --release
```

## Python 调用

`server/services/local_density.py` 会在 `server/native/`、`rust_density/target/release/` 等路径查找动态库，
也可以用环境变量 `LOCAL_DENSITY_LIB` 指定文件。找不到或加载失败时使用纯 Python 实现，结果一致。

在 `crowd.analyze()` 的返回值中，`local` 保存网格结果，`risk_level` 同时考虑全局和局部峰值。
主要字段：

```json
{
  "engine": "rust",
  "method": "foot_point_grid",
  "grid": {"cols": 4, "rows": 4},
  "calibrated": true,
  "cell_area_m2": 6.25,
  "counts": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [8, 0, 0, 0]],
  "densities": [[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0], [1.28, 0, 0, 0]],
  "total_weighted": 8.0,
  "count_pedestrian": 8,
  "count_people": 0,
  "peak_count": 8.0,
  "peak_density": 1.28,
  "peak_level": {"key": "watch", "zh": "关注", "alert": false},
  "peak_cell": {"row": 3, "col": 0, "count": 8.0, "density": 1.28, "bbox_px": [0, 75, 25, 100]},
  "peak_share": 1.0,
  "global_density": 0.08,
  "concentration": 16.0,
  "occupied_cells": 1,
  "total_cells": 16,
  "thresholds": {"watch": 1.0, "warn": 2.0, "danger": 4.0},
  "message": null
}
```

视频逐帧统计由 `FrameSeries` 汇总，包含 `peak_local_density`、`peak_local_level`、
`local_alert_frames` 和 `series_local_density`。

## 性能

本机 Python 3.10 + NumPy 2.2，单线程，300 框/帧（含 ctypes 调用和结果组装）：

| 输入形式 | Python 实现 | Rust | 加速比 |
|---|---:|---:|---:|
| ndarray(N, 6) | 338 us | 25 us | 13x |
| list of tuples（视频路径） | 170 us | 80 us | 2x |

## 测试

```bash
cargo test
```

## C ABI

```c
int local_density_compute(
    const double *boxes,   // n_boxes * 6: x1,y1,x2,y2,class_id,conf
    size_t n_boxes,
    double width, double height,
    uint32_t cols, uint32_t rows,
    double area_m2,        // <= 0 或 NaN 表示未标定
    double people_weight,
    double watch, double warn, double danger,
    double *out_counts,    // cols * rows
    double *out_densities, // cols * rows；未标定为 NaN
    double *out_stats      // 16 个 double，见 src/lib.rs 的 STAT_* 常量
);
```

返回 0 成功，-1 空指针，-2 网格参数非法。`local_density_abi_version()` 返回 2。

另有按行面积版（透视校正用）：

```c
int local_density_compute_row(
    const double *boxes, size_t n_boxes,
    double width, double height,
    uint32_t cols, uint32_t rows,
    const double *row_areas,  // rows 个：每行网格整行的地面面积 m²
    double people_weight,
    double watch, double warn, double danger,
    double *out_counts, double *out_densities, double *out_stats
);
```

返回 0 成功，-1 空指针，-2 网格非法，-3 `row_areas` 非法。
Python 侧在 `local_density(..., row_areas=[...])` 时自动改用该入口。
