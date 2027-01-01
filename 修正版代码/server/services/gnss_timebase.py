"""北斗时间基准（授时）：把 NMEA 里的 UTC 从"一个字段"变成"一条可核对的时间基准"。"""

from __future__ import annotations

import calendar
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class TimeBase:
    """一次时间基准快照。"""

    utc: str | None
    utc_epoch: float | None
    local_epoch: float | None
    delta_s: float | None
    has_date: bool
    source_zh: str
    message: str | None


def parse_utc_epoch(utc: str | None) -> float | None:
    """把 ``YYYY-MM-DDTHH:MM:SSZ`` 解析为 POSIX 秒。"""
    if not utc:
        return None
    s = utc.strip().rstrip("Zz")
    if "T" not in s:
        return None
    date_part, _, time_part = s.partition("T")
    if not date_part or not time_part:
        return None
    try:
        y, mo, d = (int(x) for x in date_part.split("-"))
    except (ValueError, TypeError):
        return None
    hms = time_part.split(":")
    if len(hms) < 2:
        return None
    try:
        hh = int(hms[0])
        mm = int(hms[1])
        # 秒可能有小数，也可能带闰秒的 "60"
        ss_f = float(hms[2]) if len(hms) > 2 else 0.0
        ss = int(ss_f)
        frac = ss_f - ss
    except (ValueError, TypeError):
        return None
    # GGA 在闰秒时可能给 60，calendar 会拒绝 -> 归到 59 由 frac 补。宁可差 1 秒，
    # 也不要因为一个闰秒把整条时间基准断掉。
    if ss > 59:
        ss = 59
    try:
        base = calendar.timegm((y, mo, d, hh, mm, ss, 0, 0, 0))
    except (ValueError, OverflowError):
        return None
    return base + frac


def build(
    *,
    utc: str | None,
    usable: bool,
    source: str,
    now: float | None = None,
    local_epoch: float | None = None,
) -> TimeBase:
    """组装时间基准。"""
    src_zh = {
        "serial": "北斗模块串口实时授时",
        "file": "北斗模块离线日志（回放）",
        "mock": "模拟源（不作为时间基准）",
        "unavailable": "未接入定位源",
    }.get(source, source or "未知来源")

    if source == "mock":
        return TimeBase(None, None, None, None, False, src_zh,
                        "当前是模拟数据源，其时间不作为基准使用。")
    if not usable:
        return TimeBase(None, None, None, None, False, src_zh,
                        "未取得有效定位解，暂不建立时间基准。")
    if not utc:
        return TimeBase(None, None, None, None, False, src_zh,
                        "定位语句中未包含 UTC 时间字段。")

    epoch = parse_utc_epoch(utc)
    if epoch is None:
        # 退化形式：只有时分秒。能显示，但不能当基准用。
        return TimeBase(utc, None, None, None, False, src_zh,
                        "当前 UTC 只有时分秒、没有日期（GGA 单句不带日期），"
                        "无法换算成绝对时刻，因此不计偏差。")

    # 回放源：时刻可信、可比对，但不能与本机时钟相减
    if source == "file":
        return TimeBase(utc, epoch, None, None, True, src_zh,
                        "这是离线日志中的时刻，与本机时钟相差的是回放时间跨度，"
                        "不是时钟偏差，故不计偏差。")

    if local_epoch is None:
        local_epoch = time.time()
    delta = epoch - local_epoch
    return TimeBase(utc, epoch, local_epoch, round(delta, 3), True, src_zh, None)
