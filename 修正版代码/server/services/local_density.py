"""局部人群密度（local crowd density），Rust 加速 + 纯 Python 回退。"""
from __future__ import annotations

import ctypes
import logging
import math
import os
from pathlib import Path

log = logging.getLogger("server.local_density")

CLS_PEDESTRIAN = 0
CLS_PEOPLE = 1

LEVEL_KEYS = ("normal", "watch", "warn", "danger")
_LEVEL_ZH = {"normal": "正常", "watch": "关注", "warn": "警戒", "danger": "危险"}
_ALERT_FROM = {"normal": False, "watch": False, "warn": True, "danger": True}

# Rust 输出 stats 数组的下标（与 rust_density/src/lib.rs 的 STAT_* 对齐）
_STAT_LEN = 16
_TOTAL_WEIGHTED = 0
_N_PED = 1
_N_PPL = 2
_PEAK_DENSITY = 3
_PEAK_ROW = 4
_PEAK_COL = 5
_PEAK_COUNT = 6
_GLOBAL_DENSITY = 7
_PEAK_OVER_MEAN = 8
_PEAK_LEVEL_CODE = 9
_OCCUPIED_CELLS = 10
_TOTAL_CELLS = 11
_PEAK_SHARE = 12
_CELL_AREA = 13
_TOTAL_RAW = 14
_TOTAL_AREA = 15

_NAN = float("nan")

try:  # 模块级缓存，避免每帧重复 import
    import numpy as _np
except Exception:  # noqa: BLE001
    _np = None

_LIB = None
_LIB_TRIED = False
_RUST_FALLBACK_WARNED = False


# --------------------------------------------------------------------------- #
# Rust 动态库加载
# --------------------------------------------------------------------------- #
def _candidate_paths():
    """按优先级列出可能的动态库位置。"""
    env = os.environ.get("LOCAL_DENSITY_LIB")
    if env:
        yield Path(env)

    server_dir = Path(__file__).resolve().parent.parent  # server/
    root = server_dir.parent                           # 修正版代码/
    names = (
        "local_density.dll",
        "liblocal_density.so",
        "liblocal_density.dylib",
        "local_density.so",
    )
    for name in names:
        yield server_dir / "native" / name
        yield root / "rust_density" / "target" / "release" / name
        yield root / "rust_density" / "target" / "debug" / name


def _load_lib():
    """加载 Rust 动态库；失败返回 None（之后走纯 Python 回退）。只尝试一次。"""
    global _LIB, _LIB_TRIED
    if _LIB_TRIED:
        return _LIB
    _LIB_TRIED = True

    for path in _candidate_paths():
        try:
            if not path.is_file():
                continue
            lib = ctypes.CDLL(str(path))
            fn = lib.local_density_compute
            fn.argtypes = [
                ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_uint32, ctypes.c_uint32,
                ctypes.c_double, ctypes.c_double,
                ctypes.c_double, ctypes.c_double, ctypes.c_double,
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
                ctypes.POINTER(ctypes.c_double),
            ]
            fn.restype = ctypes.c_int
            lib.local_density_abi_version.restype = ctypes.c_uint32
            if lib.local_density_abi_version() not in (1, 2):
                log.warning("local_density: 动态库 ABI 版本不匹配，跳过 %s", path)
                continue
            if hasattr(lib, "local_density_compute_row"):
                fn_row = lib.local_density_compute_row
                fn_row.argtypes = [
                    ctypes.POINTER(ctypes.c_double), ctypes.c_size_t,
                    ctypes.c_double, ctypes.c_double,
                    ctypes.c_uint32, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.c_double,
                    ctypes.c_double, ctypes.c_double, ctypes.c_double,
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                    ctypes.POINTER(ctypes.c_double),
                ]
                fn_row.restype = ctypes.c_int
            _LIB = lib
            log.info("local_density: 使用 Rust 加速库 %s", path)
            return _LIB
        except Exception as exc:  # noqa: BLE001
            log.warning("local_density: 加载 %s 失败：%s", path, exc)
    _LIB = None
    return None


def reset_library_cache() -> None:
    """测试/热更新用：清空动态库缓存，下次调用重新查找。"""
    global _LIB, _LIB_TRIED
    _LIB = None
    _LIB_TRIED = False


def library_available() -> bool:
    return _load_lib() is not None


# --------------------------------------------------------------------------- #
# 通用工具
# --------------------------------------------------------------------------- #
def _level_code(density, watch: float, warn: float, danger: float) -> int:
    if density is None or (isinstance(density, float) and math.isnan(density)):
        return -1
    if density >= danger:
        return 3
    if density >= warn:
        return 2
    if density >= watch:
        return 1
    return 0


def _cell_index(value: float, extent: float, n: int) -> int:
    if n <= 1:
        return 0
    if not (extent > 0.0) or not math.isfinite(value):
        return 0
    f = (value / extent) * n
    if f <= 0.0:
        return 0
    if f >= n:
        return n - 1
    return int(math.floor(f))


# --------------------------------------------------------------------------- #
# 纯 Python 实现（与 Rust 逐条对应，作为回退与对照）
# --------------------------------------------------------------------------- #
def _compute_python(boxes, width, height, cols, rows, area, weight, watch, warn, danger,
                    row_areas=None):
    ncells = cols * rows
    counts = [0.0] * ncells
    n_ped = 0.0
    n_ppl = 0.0

    if boxes is not None:
        for b in boxes:
            try:
                cls_f = float(b[4])
                if not math.isfinite(cls_f):
                    continue
                cls = int(cls_f)
            except (TypeError, ValueError, IndexError, OverflowError):
                continue

            try:
                x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            except (TypeError, ValueError, IndexError):
                continue
            if not all(math.isfinite(v) for v in (x1, y1, x2, y2)):
                continue

            if cls == CLS_PEDESTRIAN:
                w = 1.0
                is_ped = True
            elif cls == CLS_PEOPLE:
                w = weight
                is_ped = False
            else:
                continue

            cx = (x1 + x2) * 0.5
            cy = y2
            col = _cell_index(cx, width, cols)
            row = _cell_index(cy, height, rows)
            counts[row * cols + col] += w

            # 计数放在坐标校验之后，保证人数与真正入格的人一致
            if is_ped:
                n_ped += 1.0
            else:
                n_ppl += 1.0

    total_weighted = sum(counts)

    # 按行面积（梯形/透视校正）优先于整幅均分
    row_ok = (
        isinstance(row_areas, (list, tuple)) and len(row_areas) == rows
        and all(math.isfinite(a) and a > 0 for a in row_areas)
    )
    total_area = sum(float(a) for a in row_areas) if row_ok else 0.0
    if row_ok:
        calibrated = True
        area_v = total_area
    else:
        calibrated = area is not None and math.isfinite(area) and area > 0
        area_v = float(area) if calibrated else 0.0

    def _cell_area(r: int) -> float:
        if row_ok:
            return float(row_areas[r]) / cols
        return area_v / ncells if calibrated else _NAN

    if calibrated:
        densities = [c / _cell_area(i // cols) for i, c in enumerate(counts)]
    else:
        densities = [_NAN] * ncells

    if calibrated:
        peak_idx = None
        peak_count = 0.0
        best = _NAN
        for i, c in enumerate(counts):
            if c <= 0:
                continue
            d = densities[i]
            if math.isfinite(d) and (best is _NAN or d > best):
                best = d
                peak_count = c
                peak_idx = i
    else:
        peak_idx = None
        peak_count = 0.0
        for i, c in enumerate(counts):
            if c > peak_count:
                peak_count = c
                peak_idx = i

    if peak_idx is None:
        peak_row, peak_col = -1.0, -1.0
    else:
        peak_row = float(peak_idx // cols)
        peak_col = float(peak_idx % cols)

    if calibrated:
        peak_density = densities[peak_idx] if peak_idx is not None else 0.0
        global_density = total_weighted / area_v
    else:
        peak_density = _NAN
        global_density = _NAN

    if calibrated and global_density > 0 and math.isfinite(peak_density):
        peak_over_mean = peak_density / global_density
    else:
        peak_over_mean = _NAN

    peak_level_code = (
        _level_code(peak_density, watch, warn, danger) if calibrated else -1
    )
    occupied = float(sum(1 for c in counts if c > 0))
    peak_share = (peak_count / total_weighted) if total_weighted > 0 else 0.0

    stats = [0.0] * _STAT_LEN
    stats[_TOTAL_WEIGHTED] = total_weighted
    stats[_N_PED] = n_ped
    stats[_N_PPL] = n_ppl
    stats[_PEAK_DENSITY] = peak_density
    stats[_PEAK_ROW] = peak_row
    stats[_PEAK_COL] = peak_col
    stats[_PEAK_COUNT] = peak_count
    stats[_GLOBAL_DENSITY] = global_density
    stats[_PEAK_OVER_MEAN] = peak_over_mean
    stats[_PEAK_LEVEL_CODE] = float(peak_level_code)
    stats[_OCCUPIED_CELLS] = occupied
    stats[_TOTAL_CELLS] = float(ncells)
    stats[_PEAK_SHARE] = peak_share
    stats[_CELL_AREA] = ((total_area if row_ok else area_v) / ncells) if (calibrated and ncells) else _NAN
    stats[_TOTAL_AREA] = total_area if row_ok else (area_v if calibrated else _NAN)
    stats[_TOTAL_RAW] = n_ped + n_ppl
    return counts, densities, stats


# --------------------------------------------------------------------------- #
# Rust 调用
# --------------------------------------------------------------------------- #
def _compute_rust(lib, boxes, width, height, cols, rows, area, weight, watch, warn, danger,
                  row_areas=None):
    """调用 Rust 动态库；返回 (counts, densities, stats) 或 None。"""
    try:
        ncells = cols * rows
        P = ctypes.POINTER(ctypes.c_double)

        if _np is not None:
            if boxes is None:
                arr = _np.empty((0, 6), dtype=_np.float64)
            else:
                arr = _np.asarray(boxes, dtype=_np.float64)
                if arr.size == 0:
                    arr = _np.empty((0, 6), dtype=_np.float64)
                else:
                    if arr.ndim == 1 and arr.size % 6 == 0:
                        arr = arr.reshape(-1, 6)
                    if arr.ndim != 2 or arr.shape[1] != 6:
                        # 非标准输入（如 5 元组 / 混合长度）交给 Python 回退逐框容错
                        return None
                    arr = _np.ascontiguousarray(arr)
            n = int(arr.shape[0])
            counts = _np.zeros(ncells, dtype=_np.float64)
            dens = _np.empty(ncells, dtype=_np.float64)
            stats = _np.zeros(_STAT_LEN, dtype=_np.float64)
            if row_areas is not None and hasattr(lib, "local_density_compute_row"):
                ra_np = _np.ascontiguousarray(_np.asarray(row_areas, dtype=_np.float64))
                rc = lib.local_density_compute_row(
                    arr.ctypes.data_as(P), ctypes.c_size_t(n),
                    ctypes.c_double(width), ctypes.c_double(height),
                    ctypes.c_uint32(cols), ctypes.c_uint32(rows),
                    ra_np.ctypes.data_as(P),
                    ctypes.c_double(weight),
                    ctypes.c_double(watch), ctypes.c_double(warn), ctypes.c_double(danger),
                    counts.ctypes.data_as(P), dens.ctypes.data_as(P), stats.ctypes.data_as(P),
                )
            else:
                rc = lib.local_density_compute(
                    arr.ctypes.data_as(P), ctypes.c_size_t(n),
                    ctypes.c_double(width), ctypes.c_double(height),
                    ctypes.c_uint32(cols), ctypes.c_uint32(rows),
                    ctypes.c_double(area if area is not None else 0.0),
                    ctypes.c_double(weight),
                    ctypes.c_double(watch), ctypes.c_double(warn), ctypes.c_double(danger),
                    counts.ctypes.data_as(P), dens.ctypes.data_as(P), stats.ctypes.data_as(P),
                )
            if rc != 0:
                return None
            return counts.tolist(), dens.tolist(), stats.tolist()

        if row_areas is not None:
            return None  # 无 numpy 时按行面积路径交给 Python 回退实现

        # 无 numpy 时的 ctypes 缓冲（慢一些，但保证可用）
        flat = []
        if boxes is not None:
            for b in boxes:
                if len(b) < 5:
                    return None
                flat.extend([float(b[0]), float(b[1]), float(b[2]), float(b[3]),
                             float(b[4]), float(b[5]) if len(b) > 5 else 0.0])
        n = len(flat) // 6
        buf_in = (ctypes.c_double * max(1, len(flat)))(*flat)
        out_counts = (ctypes.c_double * ncells)()
        out_dens = (ctypes.c_double * ncells)()
        out_stats = (ctypes.c_double * _STAT_LEN)()
        rc = lib.local_density_compute(
            ctypes.cast(buf_in, P), ctypes.c_size_t(n),
            ctypes.c_double(width), ctypes.c_double(height),
            ctypes.c_uint32(cols), ctypes.c_uint32(rows),
            ctypes.c_double(area if area is not None else 0.0),
            ctypes.c_double(weight),
            ctypes.c_double(watch), ctypes.c_double(warn), ctypes.c_double(danger),
            ctypes.cast(out_counts, P), ctypes.cast(out_dens, P), ctypes.cast(out_stats, P),
        )
        if rc != 0:
            return None
        return list(out_counts), list(out_dens), list(out_stats)
    except Exception:  # noqa: BLE001
        return None


# --------------------------------------------------------------------------- #
# 结果组装
# --------------------------------------------------------------------------- #
def _build_result(engine: str, counts_flat, densities_flat, stats,
                  width: float, height: float, cols: int, rows: int,
                  watch: float, warn: float, danger: float) -> dict:
    cell_area = stats[_CELL_AREA]
    calibrated = bool(math.isfinite(cell_area) and cell_area > 0)

    counts2d = [[round(counts_flat[r * cols + c], 3) for c in range(cols)]
                for r in range(rows)]
    densities2d = None
    if calibrated:
        densities2d = [[round(densities_flat[r * cols + c], 3) for c in range(cols)]
                       for r in range(rows)]

    peak_density = None
    if calibrated and math.isfinite(stats[_PEAK_DENSITY]):
        peak_density = round(stats[_PEAK_DENSITY], 3)

    global_density = None
    if calibrated and math.isfinite(stats[_GLOBAL_DENSITY]):
        global_density = round(stats[_GLOBAL_DENSITY], 3)

    concentration = None
    if math.isfinite(stats[_PEAK_OVER_MEAN]):
        concentration = round(stats[_PEAK_OVER_MEAN], 3)

    code = int(stats[_PEAK_LEVEL_CODE])
    peak_level = None
    if code >= 0:
        key = LEVEL_KEYS[code]
        peak_level = {"key": key, "zh": _LEVEL_ZH[key], "alert": _ALERT_FROM[key]}

    peak_row = int(stats[_PEAK_ROW])
    peak_col = int(stats[_PEAK_COL])
    peak_count = stats[_PEAK_COUNT]
    peak_cell = None
    if peak_row >= 0 and peak_col >= 0:
        cw = width / cols if cols else 0.0
        ch = height / rows if rows else 0.0
        peak_cell = {
            "row": peak_row,
            "col": peak_col,
            "count": round(peak_count, 3),
            "density": peak_density,
            "bbox_px": [
                round(peak_col * cw, 2), round(peak_row * ch, 2),
                round((peak_col + 1) * cw, 2), round((peak_row + 1) * ch, 2),
            ],
        }

    return {
        "engine": engine,
        "method": "foot_point_grid",
        "grid": {"cols": cols, "rows": rows},
        "calibrated": calibrated,
        "cell_area_m2": round(cell_area, 4) if calibrated else None,
        "counts": counts2d,
        "densities": densities2d,
        "total_weighted": round(stats[_TOTAL_WEIGHTED], 3),
        "count_pedestrian": int(stats[_N_PED]),
        "count_people": int(stats[_N_PPL]),
        "peak_count": round(peak_count, 3),
        "peak_density": peak_density,
        "peak_level": peak_level,
        "peak_cell": peak_cell,
        "peak_share": round(stats[_PEAK_SHARE], 4),
        "global_density": global_density,
        "concentration": concentration,
        "occupied_cells": int(stats[_OCCUPIED_CELLS]),
        "total_cells": int(stats[_TOTAL_CELLS]),
        "thresholds": {"watch": watch, "warn": warn, "danger": danger},
        "message": None if calibrated else
        "未标定画面实际面积，局部只给各格人数、不给局部密度。",
    }


# --------------------------------------------------------------------------- #
# 对外接口
# --------------------------------------------------------------------------- #
def local_density(
    boxes,
    width: float,
    height: float,
    *,
    area_m2: float | None = None,
    people_weight: float = 1.0,
    watch: float = 1.0,
    warn: float = 2.0,
    danger: float = 4.0,
    cols: int = 4,
    rows: int = 4,
    engine: str = "auto",
    row_areas: list | None = None,
) -> dict:
    """计算局部人群密度网格与热点。row_areas：每行网格整行的地面面积（m²），用于透视校正。"""
    try:
        cols = int(cols)
        rows = int(rows)
    except (TypeError, ValueError):
        cols, rows = 4, 4
    cols = max(1, min(cols, 512))
    rows = max(1, min(rows, 512))

    try:
        width = float(width or 0.0)
        height = float(height or 0.0)
    except (TypeError, ValueError):
        width, height = 0.0, 0.0
    if not math.isfinite(width) or width < 0:
        width = 0.0
    if not math.isfinite(height) or height < 0:
        height = 0.0

    try:
        weight = float(people_weight)
        if not math.isfinite(weight) or weight <= 0:
            weight = 1.0
    except (TypeError, ValueError):
        weight = 1.0
    area = None
    if area_m2 is not None:
        try:
            a = float(area_m2)
            if math.isfinite(a) and a > 0:
                area = a
        except (TypeError, ValueError):
            area = None

    def _thr(v, default):
        try:
            f = float(v)
            return f if math.isfinite(f) else default
        except (TypeError, ValueError):
            return default

    watch, warn, danger = _thr(watch, 1.0), _thr(warn, 2.0), _thr(danger, 4.0)

    ra = None
    if row_areas is not None:
        try:
            cand = [float(a) for a in row_areas]
            if len(cand) == rows and all(math.isfinite(a) and a > 0 for a in cand):
                ra = cand
        except (TypeError, ValueError):
            ra = None

    engine = engine if engine in ("auto", "rust", "python") else "auto"

    if engine in ("auto", "rust"):
        lib = _load_lib()
        if lib is not None:
            got = _compute_rust(lib, boxes, width, height, cols, rows,
                                area, weight, watch, warn, danger, ra)
            if got is not None:
                counts, dens, stats = got
                return _build_result("rust", counts, dens, stats,
                                     width, height, cols, rows, watch, warn, danger)
            global _RUST_FALLBACK_WARNED
            if not _RUST_FALLBACK_WARNED:
                _RUST_FALLBACK_WARNED = True
                log.warning("local_density: Rust 路径失败，已回退到 Python 实现（不重复告警）")
        elif engine == "rust":
            log.warning("local_density: 未找到 Rust 动态库，回退到 Python 实现")

    counts, dens, stats = _compute_python(
        boxes, width, height, cols, rows, area, weight, watch, warn, danger, ra
    )
    return _build_result("python", counts, dens, stats,
                         width, height, cols, rows, watch, warn, danger)
