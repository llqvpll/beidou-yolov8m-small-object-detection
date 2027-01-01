"""人群密度监测与聚集预警。"""
from __future__ import annotations

import logging
import math

from .local_density import local_density as _analyze_local

log = logging.getLogger("server.crowd")

# VisDrone 官方类别索引
CLS_PEDESTRIAN = 0
CLS_PEOPLE = 1
CROWD_CLASS_IDS = (CLS_PEDESTRIAN, CLS_PEOPLE)

# 各级：(下界, 上界, key, 中文名, 是否触发预警)
_LEVEL_KEYS = ("normal", "watch", "warn", "danger")
_LEVEL_ZH = {"normal": "正常", "watch": "关注", "warn": "警戒", "danger": "危险"}
# 只有「警戒」及以上才算预警事件
_ALERT_FROM = {"normal": False, "watch": False, "warn": True, "danger": True}


def level_of(density: float | None, watch: float = 1.0, warn: float = 2.0,
             danger: float = 4.0) -> dict | None:
    """按密度返回分级。density 为 None（未标定）时返回 None，不给假结论。"""
    if density is None:
        return None
    if density >= danger:
        key = "danger"
    elif density >= warn:
        key = "warn"
    elif density >= watch:
        key = "watch"
    else:
        key = "normal"
    return {"key": key, "zh": _LEVEL_ZH[key], "alert": _ALERT_FROM[key]}


def estimate_gsd_from_boxes(
    boxes,
    *,
    person_width_m: float = 0.45,
    min_boxes: int = 8,
    person_height_m: float = 1.65,
) -> dict | None:
    """按行人框尺寸反推 GSD（米/像素）。

    俯拍视角下行人框宽度近似等于肩宽（约 0.45 m）、高度近似等于身高（约 1.65 m）。
    取所有 pedestrian(0) 框宽度的中位数（抗离群）除以参考肩宽，得到米/像素；
    再由画面分辨率推出地面覆盖面积。

    - 只用 pedestrian 框：people 是"多人合一"的密集标注，宽度不可靠；
    - 宽高比异常的框（只露头 / 严重截断）不参与统计：正常行人框大致在 0.15~0.9；
    - 宽度中位数小于 1px（不可靠）时改用身高先验兜底；
    - 框数不足 min_boxes 或 GSD 超出合理范围时不估算；
    - 返回 ``{"gsd_m_per_px", "median_px", "n_boxes", "spread", "quality",
      "method", "gsd_height_m_per_px"}``，quality 按 IQR/中位数 粗分 good/fair/poor。
    """
    import statistics

    if boxes is None:
        return None
    widths: list[float] = []
    heights: list[float] = []
    for b in boxes:
        try:
            if int(b[4]) != CLS_PEDESTRIAN:
                continue
            w = float(b[2]) - float(b[0])
            h = float(b[3]) - float(b[1])
        except (TypeError, ValueError, IndexError):
            continue
        if w > 0 and h > 0 and math.isfinite(w) and math.isfinite(h):
            widths.append(w)
            heights.append(h)
    need = max(1, int(min_boxes))
    if len(widths) < need:
        return None

    # 宽高比过滤：只露头 / 严重遮挡 / 异常标注的框宽高比明显偏离正常行人，
    # 保留数量足够时才启用过滤（避免样本太少时误杀）。
    keep = [i for i, (w, h) in enumerate(zip(widths, heights))
            if 0.15 <= (w / h) <= 0.9]
    if len(keep) >= need:
        widths = [widths[i] for i in keep]
        heights = [heights[i] for i in keep]

    median_w = statistics.median(widths)
    median_h = statistics.median(heights)
    method = "width"
    median_px = median_w
    if math.isfinite(median_w) and median_w >= 1.0:
        gsd = float(person_width_m) / median_w
    elif math.isfinite(median_h) and median_h >= 1.0:
        # 宽度太小不可靠（远景小框量化误差大），改用身高先验兜底
        method = "height"
        median_px = median_h
        gsd = float(person_height_m) / median_h
    else:
        return None
    if not math.isfinite(gsd) or gsd < 0.0005 or gsd > 1.0:
        return None

    try:
        q = statistics.quantiles(widths, n=4)
        spread = (q[2] - q[0]) / median_w if median_w > 0 else 0.0
    except Exception:  # noqa: BLE001
        spread = 0.0
    quality = "good" if spread < 0.35 else ("fair" if spread < 0.7 else "poor")
    gsd_h = (float(person_height_m) / median_h) if (median_h >= 1.0 and math.isfinite(median_h)) else None
    return {
        "gsd_m_per_px": gsd,
        "median_px": median_px,
        "n_boxes": len(widths),
        "spread": round(spread, 3),
        "quality": quality,
        "method": method,
        "gsd_height_m_per_px": round(gsd_h, 5) if gsd_h is not None else None,
    }


def estimate_gsd_rows_from_boxes(
    boxes,
    width: float,
    height: float,
    *,
    person_width_m: float = 0.45,
    bands: int = 16,
    min_per_band: int = 3,
    min_boxes: int = 8,
    grid_rows: int = 4,
) -> dict | None:
    """按行估算 GSD 并生成每行网格面积（梯形/透视校正）。

    斜拍时画面上下比例尺不同（远小近大，画面实际是梯形）。把画面按高度分成
    bands 个横带，统计每带 pedestrian 框宽度的中位数 -> 该带 GSD；对
    （带中心 y, GSD）做线性拟合得 mpp(y)，再按网格行积分出每行整行的地面面积：

        row_area[r] = W * Σ_{y∈行r} mpp(y)²

    单元格面积 = row_area[r] / cols，从而远处格、近处格各用各的面积。
    有数据的带 < 2、或拟合出的近/远比例尺比值不在 [1.05, 8] 时不校正：
    近正俯视 -> 回退整幅中位数；畸变离谱 -> 宁可不估。
    """
    import statistics

    if boxes is None:
        return None
    try:
        bands = max(2, int(bands))
        min_per_band = max(1, int(min_per_band))
        min_boxes = max(1, int(min_boxes))
        grid_rows = max(1, int(grid_rows))
    except (TypeError, ValueError):
        return None
    if not (width > 0 and height > 0):
        return None

    pts = []  # (落脚点 y, 框宽)
    for b in boxes:
        try:
            if int(b[4]) != CLS_PEDESTRIAN:
                continue
            _x1, _y1, _x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            w = float(b[2]) - float(b[0])
        except (TypeError, ValueError, IndexError):
            continue
        if 0 <= y2 <= height and w > 0 and math.isfinite(w):
            pts.append((y2, w))
    if len(pts) < min_boxes:
        return None

    band_h = height / bands
    samples = []  # (带中心 y, 该带 GSD)
    for i in range(bands):
        lo, hi = i * band_h, (i + 1) * band_h
        ws = [w for (y, w) in pts if lo <= y < hi]
        if i == bands - 1:
            ws += [w for (y, w) in pts if y == height]
        if len(ws) < min_per_band:
            continue
        med = statistics.median(ws)
        if med < 1.0:
            continue
        samples.append(((lo + hi) / 2.0, person_width_m / med))
    if len(samples) < 2:
        return None

    n = len(samples)
    sx = sum(x for x, _ in samples)
    sy = sum(v for _, v in samples)
    sxx = sum(x * x for x, _ in samples)
    sxy = sum(x * v for x, v in samples)
    denom = n * sxx - sx * sx
    if abs(denom) < 1e-12:
        return None
    b_slope = (n * sxy - sx * sy) / denom
    a_inter = (sy - b_slope * sx) / n

    def mpp_at(y: float) -> float:
        return a_inter + b_slope * y

    far = mpp_at(0.0)       # 画面顶部（远）
    near = mpp_at(height)   # 画面底部（近）
    if not (math.isfinite(far) and math.isfinite(near) and far > 0 and near > 0):
        return None
    ratio = max(far, near) / min(far, near)
    if ratio < 1.05 or ratio > 8.0:
        return None

    row_h = height / grid_rows
    row_areas = []
    for r in range(grid_rows):
        y0 = r * row_h
        y1 = (r + 1) * row_h
        acc = 0.0
        y = math.ceil(y0)
        while y < y1:
            m = mpp_at(y + 0.5)
            if m > 0 and math.isfinite(m):
                acc += m * m
            y += 1
        row_areas.append(width * acc)
    if any((not math.isfinite(x)) or x <= 0 for x in row_areas):
        return None

    return {
        "row_areas": row_areas,
        "near_m_per_px": round(near, 5),
        "far_m_per_px": round(far, 5),
        "ratio": round(ratio, 3),
        "bands_used": len(samples),
        "n_boxes": len(pts),
    }


def analyze(
    boxes,
    width: int,
    height: int,
    *,
    area_m2: float | None = None,
    meters_per_px: float | None = None,
    people_weight: float = 1.0,
    watch: float = 1.0,
    warn: float = 2.0,
    danger: float = 4.0,
    local_enabled: bool = True,
    local_cols: int = 4,
    local_rows: int = 4,
    auto_gsd: bool = True,
    person_width_m: float = 0.45,
    person_height_m: float = 1.65,
    min_gsd_boxes: int = 8,
    gsd_bands: int = 16,
    gsd_min_per_band: int = 3,
) -> dict:
    """从检测结果统计人群，返回 ``{"count", ..., "density", "level", "local", ...}``。"""
    n_ped = 0
    n_ppl = 0
    box_area = 0.0

    # 注意别写 `boxes or ()`：推理管线传的是 ndarray，
    # 真值判断会抛 "truth value of an array ... is ambiguous"。
    if boxes is None:
        boxes = ()
    for b in boxes:
        cid = int(b[4])
        if cid not in CROWD_CLASS_IDS:
            continue
        if cid == CLS_PEDESTRIAN:
            n_ped += 1
        else:
            n_ppl += 1
        x1, y1, x2, y2 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
        box_area += max(0.0, x2 - x1) * max(0.0, y2 - y1)

    weight = 1.0
    try:
        wf = float(people_weight) if people_weight else 1.0
        if math.isfinite(wf) and wf > 0:
            weight = wf
    except (TypeError, ValueError):
        weight = 1.0
    total = n_ped + n_ppl * weight

    # ---- 面积与密度 ----
    # 优先级：手填面积 > 手填比例尺 > 行人框尺寸估算（auto_gsd）
    area = None
    gsd_info = None
    area_estimated = False
    perspective = False
    row_areas_for_grid = None
    if area_m2 and area_m2 > 0:
        area = float(area_m2)
    elif meters_per_px and meters_per_px > 0:
        area = float(width) * float(height) * (float(meters_per_px) ** 2)
    elif auto_gsd:
        perspective = False
        gsd_info = estimate_gsd_rows_from_boxes(
            boxes, width, height,
            person_width_m=person_width_m,
            bands=gsd_bands, min_per_band=gsd_min_per_band,
            min_boxes=min_gsd_boxes, grid_rows=local_rows,
        )
        if gsd_info:
            row_areas_for_grid = gsd_info["row_areas"]
            area = sum(row_areas_for_grid)
            area_estimated = True
            perspective = True
        else:
            gsd_info = estimate_gsd_from_boxes(
                boxes, person_width_m=person_width_m, min_boxes=min_gsd_boxes,
                person_height_m=person_height_m,
            )
            if gsd_info:
                gsd = gsd_info["gsd_m_per_px"]
                area = float(width) * float(height) * (gsd ** 2)
                area_estimated = True

    density = (total / area) if (area and area > 0) else None
    level = level_of(density, watch=watch, warn=warn, danger=danger)

    # ---- 尺度无关的拥挤度参考（无需标定）----
    frame_area = float(width) * float(height)
    occupancy = min(1.0, box_area / frame_area) if frame_area > 0 else 0.0

    # ---- 局部密度（人数统计之后的网格热点分析）----
    # 全局密度容易被"角落聚集、其余空旷"平均掉；这里按网格算局部密度，
    # 取峰值格作为热点，给出与全局同口径的分级。
    local = None
    if local_enabled:
        local = _analyze_local(
            boxes, width, height,
            area_m2=None if perspective else area,
            row_areas=row_areas_for_grid,
            people_weight=weight,
            watch=watch, warn=warn, danger=danger,
            cols=local_cols, rows=local_rows,
        )
        if local is not None:
            local["estimated"] = area_estimated
            local["perspective"] = perspective

    # 风险等级：全局等级与局部峰值等级取更严重者（局部更严重时以局部为准）。
    risk_level = level
    risk_basis = "global" if level is not None else None
    if local is not None and local.get("peak_level") is not None:
        if level is None or _LEVEL_KEYS.index(local["peak_level"]["key"]) > _LEVEL_KEYS.index(level["key"]):
            risk_level = local["peak_level"]
            risk_basis = "local_peak"

    msg = None
    if density is None:
        msg = ("未标定画面实际面积，只给出人数与画面占比；"
               "传入 area_m2 或 meters_per_px 即可得到密度与分级，"
               "或使用足够多的行人框自动估算。")
    elif area_estimated and gsd_info and perspective:
        msg = (f"面积按行人框尺寸估算（透视校正）：远 {gsd_info['far_m_per_px']:.4f} / "
               f"近 {gsd_info['near_m_per_px']:.4f} m/px，画面≈{area:.0f} m²，"
               "非实测；如知道实际覆盖面积请填写 area_m2 覆盖。")
    elif area_estimated and gsd_info:
        msg = (f"面积按行人框尺寸估算：GSD≈{gsd_info['gsd_m_per_px']:.4f} m/px，"
               f"依据 {gsd_info['n_boxes']} 个行人框（可信度 {gsd_info['quality']}），"
               "非实测；如知道实际覆盖面积请填写 area_m2 覆盖。")

    return {
        "count": int(round(total)),
        "count_pedestrian": n_ped,
        "count_people": n_ppl,
        "people_weight": weight,
        "area_m2": round(area, 2) if area else None,
        "density": round(density, 3) if density is not None else None,
        "level": level,
        "occupancy_ratio": round(occupancy, 4),
        "calibrated": density is not None,
        "thresholds": {"watch": watch, "warn": warn, "danger": danger},
        "message": msg,
        "area_estimated": area_estimated,
        "perspective_corrected": bool(perspective),
        "gsd_m_per_px": round(gsd_info["gsd_m_per_px"], 5)
        if (gsd_info and not perspective) else None,
        "gsd_near_m_per_px": gsd_info.get("near_m_per_px") if (gsd_info and perspective) else None,
        "gsd_far_m_per_px": gsd_info.get("far_m_per_px") if (gsd_info and perspective) else None,
        "gsd_quality": gsd_info["quality"] if (gsd_info and not perspective) else None,
        "gsd_n_boxes": gsd_info["n_boxes"] if gsd_info else None,
        "gsd_method": gsd_info.get("method") if (gsd_info and not perspective) else None,
        "gsd_height_m_per_px": gsd_info.get("gsd_height_m_per_px")
        if (gsd_info and not perspective) else None,
        # ---- 局部密度（网格法，Rust 加速）----
        "local": local,
        "risk_level": risk_level,
        "risk_basis": risk_basis,
        "alert": bool(risk_level and risk_level.get("alert")),
    }


class _SeriesBuffer:
    """有界序列：超过 max_points 后按 2 倍步长在线抽稀，保留首尾。"""

    def __init__(self, max_points: int) -> None:
        self.max_points = max(10, int(max_points))
        self.values: list = []
        self.stride = 1
        self._ctr = 0
        self._pending = None

    def push(self, value) -> None:
        self._pending = value
        self._ctr += 1
        if self._ctr >= self.stride:
            self._ctr = 0
            self.values.append(value)
            if len(self.values) > self.max_points:
                self.values = self.values[::2]
                self.stride *= 2

    def result(self) -> list:
        vals = list(self.values)
        if vals and self._pending is not None:
            vals[-1] = self._pending
        return vals


class FrameSeries:
    """视频逐帧人群累积器。

    序列长度固定上限（默认 300 点），超长视频在线降采样，内存不随帧数增长；
    均值与峰值由累计量统计，不依赖序列本身。
    """

    def __init__(self, max_points: int = 300) -> None:
        self.max_points = max(10, int(max_points))
        self._counts = _SeriesBuffer(self.max_points)
        self._densities = _SeriesBuffer(self.max_points)
        self._local_densities = _SeriesBuffer(self.max_points)
        self.frames = 0
        self._sum_count = 0.0
        self._peak_count = 0
        self._sum_density = 0.0
        self._n_density = 0
        self._peak_density: float | None = None
        self._sum_local = 0.0
        self._n_local = 0
        self._peak_local: float | None = None
        self.peak_level = "normal"
        self.alert_frames = 0
        self.peak_local_level = "normal"
        self.local_alert_frames = 0
        self.local_level_seen = False

    def add(self, count: int, density: float | None, level: dict | None, *,
            local_peak_density: float | None = None,
            local_level: dict | None = None) -> None:
        self.frames += 1
        c = int(count)
        self._sum_count += c
        if c > self._peak_count:
            self._peak_count = c
        self._counts.push(c)
        if density is not None:
            d = float(density)
            self._sum_density += d
            self._n_density += 1
            if self._peak_density is None or d > self._peak_density:
                self._peak_density = d
            self._densities.push(d)
        if level:
            key = level.get("key", "normal")
            if _LEVEL_KEYS.index(key) > _LEVEL_KEYS.index(self.peak_level):
                self.peak_level = key
            if level.get("alert"):
                self.alert_frames += 1
        if local_peak_density is not None:
            lp = float(local_peak_density)
            self._sum_local += lp
            self._n_local += 1
            if self._peak_local is None or lp > self._peak_local:
                self._peak_local = lp
            self._local_densities.push(lp)
        if local_level:
            self.local_level_seen = True
            lkey = local_level.get("key", "normal")
            if _LEVEL_KEYS.index(lkey) > _LEVEL_KEYS.index(self.peak_local_level):
                self.peak_local_level = lkey
            if local_level.get("alert"):
                self.local_alert_frames += 1

    def summary(self, watch: float = 1.0, warn: float = 2.0,
                danger: float = 4.0) -> dict:
        n = self.frames
        avg_count = (self._sum_count / n) if n else 0.0
        avg_density = (self._sum_density / self._n_density) if self._n_density else None
        avg_local = (self._sum_local / self._n_local) if self._n_local else None

        return {
            "frames": n,
            "peak_count": self._peak_count,
            "avg_count": round(avg_count, 2),
            "peak_density": (
                round(self._peak_density, 3) if self._peak_density is not None else None
            ),
            "avg_density": round(avg_density, 3) if avg_density is not None else None,
            "peak_level": {
                "key": self.peak_level,
                "zh": _LEVEL_ZH[self.peak_level],
                "alert": _ALERT_FROM[self.peak_level],
            },
            "alert_frames": self.alert_frames,
            "alert_ratio": round(self.alert_frames / n, 4) if n else 0.0,
            "calibrated": bool(self._n_density),
            "thresholds": {"watch": watch, "warn": warn, "danger": danger},
            "peak_local_density": (
                round(self._peak_local, 3) if self._peak_local is not None else None
            ),
            "avg_local_density": round(avg_local, 3) if avg_local is not None else None,
            "peak_local_level": (
                {
                    "key": self.peak_local_level,
                    "zh": _LEVEL_ZH[self.peak_local_level],
                    "alert": _ALERT_FROM[self.peak_local_level],
                }
                if self.local_level_seen else None
            ),
            "local_alert_frames": self.local_alert_frames,
            "local_alert_ratio": round(self.local_alert_frames / n, 4) if n else 0.0,
            "series_count": self._counts.result(),
            "series_density": [round(x, 3) for x in self._densities.result()],
            "series_local_density": [
                round(x, 3) for x in self._local_densities.result()
            ],
        }


class LocalDensitySmoother:
    """局部密度网格的跨帧 EMA 平滑与告警滞回。

    - EMA 抑制单帧检测抖动，避免热点在相邻格之间来回跳；
    - 滞回：连续 confirm 帧达到警戒阈值才触发，连续 release 帧低于阈值才解除。
    """

    def __init__(self, alpha: float = 0.35, confirm: int = 3, release: int = 5) -> None:
        try:
            a = float(alpha)
        except (TypeError, ValueError):
            a = 0.35
        if not math.isfinite(a):
            a = 0.35
        self.alpha = min(1.0, max(0.05, a))
        self.confirm = max(1, int(confirm))
        self.release = max(1, int(release))
        self._grid: list[float] | None = None
        self.rows = 0
        self.cols = 0
        self._above = 0
        self._below = 0
        self.active = False

    def reset(self) -> None:
        self._grid = None
        self.rows = 0
        self.cols = 0
        self._above = 0
        self._below = 0
        self.active = False

    def update(self, local: dict | None, *, watch: float = 1.0, warn: float = 2.0,
               danger: float = 4.0) -> dict | None:
        if not local or not local.get("calibrated"):
            return None
        dens = local.get("densities")
        if not dens or not dens[0]:
            return None
        rows = len(dens)
        cols = len(dens[0])
        flat = [float(v) for row in dens for v in row]
        if self._grid is None or len(self._grid) != len(flat):
            self._grid = flat
            self.rows, self.cols = rows, cols
        else:
            a = self.alpha
            b = 1.0 - a
            self._grid = [a * v + b * p for v, p in zip(flat, self._grid)]

        peak_idx = 0
        peak = self._grid[0]
        for i in range(1, len(self._grid)):
            v = self._grid[i]
            if v > peak:
                peak, peak_idx = v, i
        r, c = divmod(peak_idx, cols)
        level = level_of(peak, watch, warn, danger)

        if level and level["alert"]:
            self._above += 1
            self._below = 0
            if self._above >= self.confirm:
                self.active = True
        else:
            self._above = 0
            if self.active:
                self._below += 1
                if self._below >= self.release:
                    self.active = False
                    self._below = 0

        return {
            "peak_density": round(peak, 3),
            "peak_level": level,
            "peak_cell": {"row": r, "col": c},
            "alert": bool(self.active),
        }
