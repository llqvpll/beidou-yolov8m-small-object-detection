//! 局部人群密度（local crowd density）—— Rust 加速核心。
//!
//! 与 `server/services/local_density.py` 的纯 Python 回退实现保持**同一算法**：
//!
//! 1. 画面按 `cols × rows` 网格划分（默认 4×4）。
//! 2. 每个人取 **落脚点**（bbox 底边中点 `((x1+x2)/2, y2)`）确定所在单元格：
//!    `pedestrian`(class 0) 权重 1.0，`people`(class 1) 权重 `people_weight`，
//!    其它类别忽略。`people` 是 VisDrone 的"密集人群"标注，一个框代表多人。
//! 3. 单元格密度 = 单元格加权人数 / 单元格面积（m²）。
//!    **未标定画面面积时绝不硬算密度**（输出 NaN），只给局部人数。
//! 4. 峰值单元格按人数最多选取（均匀网格下等价于密度最大）。
//!    按同一套阈值（人/m²）给出等级：`<watch 正常 | <warn 关注 | <danger 警戒 | ≥danger 危险`。
//!
//! 说明：网格是在像素平面上均分的，等价于把画面近似为均匀地面（与原有全局
//! 密度 `count / area` 的标定口径一致）。俯拍透视的远小近大未做单应性矫正，
//! 需要更精细的地面密度时应使用地面控制点标定后的 `meters_per_px`。
//!
//! 性能：输入为扁平 `f64` 数组（每框 6 个：x1,y1,x2,y2,class_id,conf），
//! 输出预分配缓冲，零堆分配（除两个长度 = 网格数的 Vec），适合逐帧调用。
//! 通过 C ABI 供 Python `ctypes` 直接调用，避免子进程/JSON 序列化开销。

use std::slice;

pub const CLS_PEDESTRIAN: i32 = 0;
pub const CLS_PEOPLE: i32 = 1;

pub const LEVEL_NONE: i32 = -1;
pub const LEVEL_NORMAL: i32 = 0;
pub const LEVEL_WATCH: i32 = 1;
pub const LEVEL_WARN: i32 = 2;
pub const LEVEL_DANGER: i32 = 3;

/// 每个框在扁平数组里占用的 `f64` 个数：x1, y1, x2, y2, class_id, conf
pub const BOX_STRIDE: usize = 6;

/// `stats` 输出数组长度
pub const STAT_LEN: usize = 16;
pub const STAT_TOTAL_WEIGHTED: usize = 0;
pub const STAT_COUNT_PEDESTRIAN: usize = 1;
pub const STAT_COUNT_PEOPLE: usize = 2;
pub const STAT_PEAK_DENSITY: usize = 3;
pub const STAT_PEAK_ROW: usize = 4;
pub const STAT_PEAK_COL: usize = 5;
pub const STAT_PEAK_COUNT: usize = 6;
pub const STAT_GLOBAL_DENSITY: usize = 7;
pub const STAT_PEAK_OVER_MEAN: usize = 8;
pub const STAT_PEAK_LEVEL_CODE: usize = 9;
pub const STAT_OCCUPIED_CELLS: usize = 10;
pub const STAT_TOTAL_CELLS: usize = 11;
pub const STAT_PEAK_SHARE: usize = 12;
pub const STAT_CELL_AREA_M2: usize = 13;
pub const STAT_TOTAL_RAW: usize = 14;
pub const STAT_RESERVED: usize = 15;

/// 局部密度计算结果（与 Python 侧字典一一对应）。
#[derive(Debug, Clone)]
pub struct GridOutcome {
    /// 每个单元格的加权人数（行优先：`row * cols + col`）
    pub counts: Vec<f64>,
    /// 每个单元格的密度（人/m²）；未标定时全为 `NaN`
    pub densities: Vec<f64>,
    /// 见 `STAT_*` 常量
    pub stats: [f64; STAT_LEN],
}

/// 等级编码：与 `server.services.crowd` 的 `normal/watch/warn/danger` 对应。
pub fn level_code(density: f64, watch: f64, warn: f64, danger: f64) -> i32 {
    if density.is_nan() {
        return LEVEL_NONE;
    }
    if density >= danger {
        LEVEL_DANGER
    } else if density >= warn {
        LEVEL_WARN
    } else if density >= watch {
        LEVEL_WATCH
    } else {
        LEVEL_NORMAL
    }
}

#[inline]
fn cell_index(v: f64, extent: f64, n: usize) -> usize {
    if n <= 1 {
        return 0;
    }
    if !(extent > 0.0) || !v.is_finite() {
        return 0;
    }
    let f = (v / extent) * (n as f64);
    if f <= 0.0 {
        0
    } else if f >= n as f64 {
        n - 1
    } else {
        f.floor() as usize
    }
}

/// 核心计算。`boxes` 为扁平数组，每 6 个 `f64` 一个框（x1,y1,x2,y2,class_id,conf）。
pub fn compute_grid(
    boxes: &[f64],
    width: f64,
    height: f64,
    cols: usize,
    rows: usize,
    area_m2: Option<f64>,
    people_weight: f64,
    watch: f64,
    warn: f64,
    danger: f64,
) -> GridOutcome {
    let cols = cols.max(1);
    let rows = rows.max(1);
    let ncells = cols.saturating_mul(rows);
    let mut counts = vec![0.0f64; ncells];

    let weight = if people_weight.is_finite() && people_weight > 0.0 {
        people_weight
    } else {
        1.0
    };

    let mut n_ped = 0.0f64;
    let mut n_ppl = 0.0f64;

    for chunk in boxes.chunks_exact(BOX_STRIDE) {
        // class_id 非有限值（NaN/Inf）时跳过：NaN as i32 会饱和成 0，
        // 被误当成 pedestrian 计入——必须先判 is_finite。
        let cls_f = chunk[4];
        if !cls_f.is_finite() {
            continue;
        }
        let cls = cls_f as i32;
        let w = match cls {
            CLS_PEDESTRIAN => 1.0,
            CLS_PEOPLE => weight,
            _ => continue,
        };

        let (x1, y1, x2, y2) = (chunk[0], chunk[1], chunk[2], chunk[3]);
        if !(x1.is_finite() && y1.is_finite() && x2.is_finite() && y2.is_finite()) {
            continue;
        }

        // 落脚点：bbox 底边中点。
        let cx = (x1 + x2) * 0.5;
        let cy = y2;
        let col = cell_index(cx, width, cols);
        let row = cell_index(cy, height, rows);
        counts[row * cols + col] += w;

        // 计数放在坐标校验之后，保证"人数"与真正入格的人一致。
        if cls == CLS_PEDESTRIAN {
            n_ped += 1.0;
        } else {
            n_ppl += 1.0;
        }
    }

    let total_weighted: f64 = counts.iter().sum();
    let total_raw = n_ped + n_ppl;

    let calibrated = matches!(area_m2, Some(a) if a.is_finite() && a > 0.0);
    let area = if calibrated { area_m2.unwrap_or(0.0) } else { 0.0 };
    let cell_area = if calibrated {
        area / (ncells as f64)
    } else {
        f64::NAN
    };

    let mut densities = vec![f64::NAN; ncells];
    if calibrated && cell_area > 0.0 {
        for (dst, c) in densities.iter_mut().zip(counts.iter()) {
            *dst = *c / cell_area;
        }
    }

    // 峰值单元格：人数最多（均匀网格下同时是密度最大）。
    let mut peak_idx: Option<usize> = None;
    let mut peak_count = 0.0f64;
    for (i, c) in counts.iter().enumerate() {
        if *c > peak_count {
            peak_count = *c;
            peak_idx = Some(i);
        }
    }

    let (peak_row, peak_col) = match peak_idx {
        Some(i) => ((i / cols) as f64, (i % cols) as f64),
        None => (-1.0, -1.0),
    };

    let peak_density = match (calibrated, peak_idx) {
        (true, Some(i)) => densities[i],
        // 已标定但没有人：峰值密度按 0 处理（等级=正常）
        (true, None) => 0.0,
        (false, _) => f64::NAN,
    };

    let global_density = if calibrated {
        total_weighted / area
    } else {
        f64::NAN
    };

    let peak_over_mean = if calibrated && global_density > 0.0 && peak_density.is_finite() {
        peak_density / global_density
    } else {
        f64::NAN
    };

    let peak_level_code = if calibrated {
        level_code(peak_density, watch, warn, danger)
    } else {
        LEVEL_NONE
    };

    let occupied_cells = counts.iter().filter(|c| **c > 0.0).count() as f64;
    let peak_share = if total_weighted > 0.0 {
        peak_count / total_weighted
    } else {
        0.0
    };

    let mut stats = [0.0f64; STAT_LEN];
    stats[STAT_TOTAL_WEIGHTED] = total_weighted;
    stats[STAT_COUNT_PEDESTRIAN] = n_ped;
    stats[STAT_COUNT_PEOPLE] = n_ppl;
    stats[STAT_PEAK_DENSITY] = peak_density;
    stats[STAT_PEAK_ROW] = peak_row;
    stats[STAT_PEAK_COL] = peak_col;
    stats[STAT_PEAK_COUNT] = peak_count;
    stats[STAT_GLOBAL_DENSITY] = global_density;
    stats[STAT_PEAK_OVER_MEAN] = peak_over_mean;
    stats[STAT_PEAK_LEVEL_CODE] = peak_level_code as f64;
    stats[STAT_OCCUPIED_CELLS] = occupied_cells;
    stats[STAT_TOTAL_CELLS] = ncells as f64;
    stats[STAT_PEAK_SHARE] = peak_share;
    stats[STAT_CELL_AREA_M2] = cell_area;
    stats[STAT_TOTAL_RAW] = total_raw;
    stats[STAT_RESERVED] = 0.0;

    GridOutcome {
        counts,
        densities,
        stats,
    }
}

/// C ABI：供 Python `ctypes` 调用。
///
/// * `boxes`           长度 `n_boxes * 6` 的 `f64` 扁平数组（x1,y1,x2,y2,class_id,conf）
/// * `area_m2`         <= 0 / NaN 表示未标定（不计算密度，只给局部人数）
/// * `out_counts`      输出：长度 `cols * rows`，每个格子的加权人数
/// * `out_densities`   输出：长度 `cols * rows`，每格密度（未标定时为 NaN）
/// * `out_stats`       输出：长度 16，布局见 `STAT_*`
///
/// 返回 0 成功；-1 空指针；-2 网格非法（0 或溢出）。
///
/// # Safety
/// 所有输出指针必须指向足够长的可写缓冲区；`boxes` 在 `n_boxes > 0` 时必须指向
/// `n_boxes * 6` 个 `f64`。
#[no_mangle]
pub unsafe extern "C" fn local_density_compute(
    boxes: *const f64,
    n_boxes: usize,
    width: f64,
    height: f64,
    cols: u32,
    rows: u32,
    area_m2: f64,
    people_weight: f64,
    watch: f64,
    warn: f64,
    danger: f64,
    out_counts: *mut f64,
    out_densities: *mut f64,
    out_stats: *mut f64,
) -> i32 {
    if cols == 0 || rows == 0 {
        return -2;
    }
    let Some(ncells) = (cols as usize).checked_mul(rows as usize) else {
        return -2;
    };
    // 防止异常调用方给出离谱的网格导致超大分配。
    if ncells > 16_777_216 {
        return -2;
    }
    if out_counts.is_null() || out_densities.is_null() || out_stats.is_null() {
        return -1;
    }
    if n_boxes > 0 && boxes.is_null() {
        return -1;
    }

    let boxes_slice: &[f64] = if n_boxes == 0 {
        &[]
    } else {
        unsafe { slice::from_raw_parts(boxes, n_boxes * BOX_STRIDE) }
    };

    let area = if area_m2.is_finite() && area_m2 > 0.0 {
        Some(area_m2)
    } else {
        None
    };

    let out = compute_grid(
        boxes_slice,
        width,
        height,
        cols as usize,
        rows as usize,
        area,
        people_weight,
        watch,
        warn,
        danger,
    );

    unsafe {
        std::ptr::copy_nonoverlapping(out.counts.as_ptr(), out_counts, ncells);
        std::ptr::copy_nonoverlapping(out.densities.as_ptr(), out_densities, ncells);
        std::ptr::copy_nonoverlapping(out.stats.as_ptr(), out_stats, STAT_LEN);
    }
    0
}

/// 版本号，方便 Python 侧确认动态库匹配。
#[no_mangle]
pub extern "C" fn local_density_abi_version() -> u32 {
    1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn boxes(items: &[(f64, f64, f64, f64, i32)]) -> Vec<f64> {
        let mut v = Vec::with_capacity(items.len() * BOX_STRIDE);
        for (x1, y1, x2, y2, cls) in items {
            v.extend_from_slice(&[*x1, *y1, *x2, *y2, *cls as f64, 0.9]);
        }
        v
    }

    fn approx(a: f64, b: f64) {
        assert!((a - b).abs() < 1e-9, "expected {b}, got {a}");
    }

    #[test]
    fn foot_point_assignment() {
        // 100x100、4x4 网格；盒子底边落在 y=90 → 行 3；(x1+x2)/2=50 → 列 2
        let b = boxes(&[(45.0, 70.0, 55.0, 90.0, CLS_PEDESTRIAN)]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        assert_eq!(r.counts.len(), 16);
        assert!(r.counts[3 * 4 + 2] == 1.0);
        // 中心 (50, 80) 也会落在同一格；这里用一个大框验证确实是按底边而非中心：
        // 盒子 y1=10, y2=20 → 中心 y=15 是行 0，底边 y=20 是行 0（边界）；
        // 换一个：y1=90, y2=98 → 中心 94 行 3，底边 98 行 3 也同格。构造跨格的：
        let b = boxes(&[(45.0, 10.0, 55.0, 30.0, CLS_PEDESTRIAN)]); // 中心 y=20 行 0，底边 30 行 1
        let r2 = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        assert_eq!(r2.stats[STAT_PEAK_ROW], 1.0);
    }

    #[test]
    fn local_density_uses_cell_area() {
        // 8 人全在左下格（行3列0），100 m² / 16 = 6.25 m²/格 → 8/6.25 = 1.28
        let mut items = Vec::new();
        for _ in 0..8 {
            items.push((5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN));
        }
        let b = boxes(&items);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.densities[3 * 4 + 0], 1.28);
        approx(r.stats[STAT_PEAK_DENSITY], 1.28);
        approx(r.stats[STAT_GLOBAL_DENSITY], 0.08);
        assert_eq!(r.stats[STAT_PEAK_ROW], 3.0);
        assert_eq!(r.stats[STAT_PEAK_COL], 0.0);
        assert_eq!(r.stats[STAT_PEAK_LEVEL_CODE], LEVEL_WATCH as f64);
        approx(r.stats[STAT_PEAK_OVER_MEAN], 16.0);
        approx(r.stats[STAT_PEAK_SHARE], 1.0);
        assert_eq!(r.stats[STAT_OCCUPIED_CELLS], 1.0);
    }

    #[test]
    fn uncalibrated_gives_nan_density_but_counts_work() {
        let b = boxes(&[(5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN)]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, None, 1.0, 1.0, 2.0, 4.0);
        assert!(r.densities.iter().all(|x| x.is_nan()));
        assert!(r.stats[STAT_PEAK_DENSITY].is_nan());
        assert_eq!(r.stats[STAT_PEAK_LEVEL_CODE], LEVEL_NONE as f64);
        approx(r.stats[STAT_PEAK_COUNT], 1.0);
        assert_eq!(r.stats[STAT_OCCUPIED_CELLS], 1.0);
    }

    #[test]
    fn people_weight_applies_to_local_counts() {
        // 2 个 people 框（weight=3）+ 1 个 pedestrian → 同格权重 7
        let b = boxes(&[
            (5.0, 60.0, 15.0, 90.0, CLS_PEOPLE),
            (5.0, 60.0, 15.0, 90.0, CLS_PEOPLE),
            (5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN),
        ]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 3.0, 1.0, 2.0, 4.0);
        approx(r.counts[3 * 4 + 0], 7.0);
        approx(r.stats[STAT_TOTAL_WEIGHTED], 7.0);
        approx(r.stats[STAT_COUNT_PEOPLE], 2.0);
        approx(r.stats[STAT_COUNT_PEDESTRIAN], 1.0);
        approx(r.densities[3 * 4 + 0], 7.0 / 6.25);
    }

    #[test]
    fn other_classes_ignored_and_empty_is_normal() {
        let b = boxes(&[
            (45.0, 70.0, 55.0, 90.0, 3), // car
            (45.0, 70.0, 55.0, 90.0, 9), // others
        ]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.stats[STAT_TOTAL_WEIGHTED], 0.0);
        approx(r.stats[STAT_PEAK_DENSITY], 0.0);
        assert_eq!(r.stats[STAT_PEAK_LEVEL_CODE], LEVEL_NORMAL as f64);
        assert_eq!(r.stats[STAT_PEAK_ROW], -1.0);
        assert_eq!(r.stats[STAT_PEAK_COL], -1.0);

        let empty = compute_grid(&[], 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(empty.stats[STAT_TOTAL_WEIGHTED], 0.0);
    }

    #[test]
    fn out_of_bounds_clamped() {
        let b = boxes(&[
            (-50.0, 100.0, -40.0, 140.0, CLS_PEDESTRIAN), // 左越界→列0；下越界→行3
            (500.0, -80.0, 600.0, -10.0, CLS_PEDESTRIAN), // 右越界→列3；上越界→行0
        ]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.counts[3 * 4 + 0], 1.0); // 行3 列0
        approx(r.counts[0 * 4 + 3], 1.0); // 行0 列3
        approx(r.stats[STAT_TOTAL_WEIGHTED], 2.0);
    }

    #[test]
    fn level_thresholds() {
        assert_eq!(level_code(0.99, 1.0, 2.0, 4.0), LEVEL_NORMAL);
        assert_eq!(level_code(1.0, 1.0, 2.0, 4.0), LEVEL_WATCH);
        assert_eq!(level_code(2.0, 1.0, 2.0, 4.0), LEVEL_WARN);
        assert_eq!(level_code(4.0, 1.0, 2.0, 4.0), LEVEL_DANGER);
        assert_eq!(level_code(f64::NAN, 1.0, 2.0, 4.0), LEVEL_NONE);
    }

    #[test]
    fn nan_class_and_bad_coords_are_skipped() {
        // class_id = NaN → 不能因为 NaN as i32 == 0 被当成 pedestrian
        let mut b = boxes(&[(5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN)]);
        b[4] = f64::NAN;
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.stats[STAT_TOTAL_WEIGHTED], 0.0);
        approx(r.stats[STAT_COUNT_PEDESTRIAN], 0.0);

        // 坐标 NaN → 跳过，且不计数
        let b = boxes(&[(f64::NAN, 60.0, 15.0, 90.0, CLS_PEDESTRIAN)]);
        let r = compute_grid(&b, 100.0, 100.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.stats[STAT_TOTAL_WEIGHTED], 0.0);
        approx(r.stats[STAT_COUNT_PEDESTRIAN], 0.0);
    }

    #[test]
    fn empty_boxes_and_zero_dims_are_safe() {
        let r = compute_grid(&[], 0.0, 0.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r.stats[STAT_TOTAL_WEIGHTED], 0.0);
        // 0 尺寸画面下放一个框：cell_index 回到 0，不越界
        let b = boxes(&[(5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN)]);
        let r2 = compute_grid(&b, 0.0, 0.0, 4, 4, Some(100.0), 1.0, 1.0, 2.0, 4.0);
        approx(r2.counts[0], 1.0);
        approx(r2.stats[STAT_TOTAL_WEIGHTED], 1.0);
    }

    #[test]
    fn c_abi_roundtrip() {
        let b = boxes(&[(5.0, 60.0, 15.0, 90.0, CLS_PEDESTRIAN)]);
        let mut counts = [0.0f64; 16];
        let mut dens = [0.0f64; 16];
        let mut stats = [0.0f64; STAT_LEN];
        let rc = unsafe {
            local_density_compute(
                b.as_ptr(),
                1,
                100.0,
                100.0,
                4,
                4,
                100.0,
                1.0,
                1.0,
                2.0,
                4.0,
                counts.as_mut_ptr(),
                dens.as_mut_ptr(),
                stats.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        approx(counts[3 * 4 + 0], 1.0);
        approx(dens[3 * 4 + 0], 1.0 / 6.25);
        approx(stats[STAT_TOTAL_WEIGHTED], 1.0);
        assert_eq!(local_density_abi_version(), 1);

        // 空指针防护
        let rc = unsafe {
            local_density_compute(
                std::ptr::null(),
                0,
                100.0,
                100.0,
                4,
                4,
                100.0,
                1.0,
                1.0,
                2.0,
                4.0,
                counts.as_mut_ptr(),
                dens.as_mut_ptr(),
                stats.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        let rc = unsafe {
            local_density_compute(
                b.as_ptr(),
                1,
                100.0,
                100.0,
                0,
                4,
                100.0,
                1.0,
                1.0,
                2.0,
                4.0,
                counts.as_mut_ptr(),
                dens.as_mut_ptr(),
                stats.as_mut_ptr(),
            )
        };
        assert_eq!(rc, -2);
    }
}
