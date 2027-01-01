"""北斗短报文编码：把一条聚集预警压进北斗短报文的长度约束里。"""

from __future__ import annotations

from dataclasses import dataclass, field

# ---------------------------------------------------------------- 长度约束

# 区域短报文：14000 bit ÷ 8 = 1750 字节
REGION_BYTES = 1750
# 全球短报文：560 bit ÷ 8 = 70 字节（即 40 个汉字 × 2 字节不会超，但全是 ASCII
# 时可用满 70 字节。这里按字节卡，是对链路最诚实的口径）
GLOBAL_BYTES = 70

# 对外展示用的"汉字数"口径，供界面写文案用
REGION_CHARS = 1000
GLOBAL_CHARS = 40

# 协议版本。写进报文首段，接收端据此选解析器，将来改字段不必换协议名。
PROTO = "B1"

# 最高一级只发"危险"，用于全球短报文的极限裁剪
LEVEL_ZH = {"normal": "正常", "watch": "关注", "warn": "警戒", "danger": "危险"}


class MessageTooLong(ValueError):
    """即使裁剪到最小也不能塞进目标长度。属于调用方的用法问题，不是数据问题。"""


@dataclass
class Alert:
    """一条待发送的聚集预警。"""

    level: str                       # normal | watch | warn | danger
    lon: float | None = None
    lat: float | None = None
    density: float | None = None     # 人/m²
    count: int | None = None         # 检出人数
    utc: str | None = None           # 北斗时间基准给出的时刻
    site: str | None = None          # 点位名，尽量短
    extra: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 校验

def crc16(data: bytes) -> int:
    """CRC-16/CCITT-FALSE。"""
    crc = 0xFFFF
    for b in data:
        crc ^= b << 8
        for _ in range(8):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if (crc & 0x8000) else (crc << 1) & 0xFFFF
    return crc


def _fmt_coord(v: float | None, neg: str, pos: str, digits: int) -> str:
    """经纬度 -> 定长字符串。未知给 ``-`` 而不是 '0.000000'。"""
    if v is None:
        return "-"
    return f"{v:.{digits}f}"


def _int_or(v, default: str = "-") -> str:
    """None -> ``-``。**0 是合法值，不能被吞掉。**"""
    if v is None:
        return default
    try:
        return str(int(round(float(v))))
    except (TypeError, ValueError):
        return default


def _build_body(a: Alert, *, compact: bool) -> str:
    """按模式拼主体（不含 CRC）。"""
    parts = [PROTO, a.level]

    if compact:
        # 经纬度 4 位小数 ≈ 11 m 量级，与单点定位精度（9 m）匹配。
        # 再写更多位是虚假精度，基准点本身就没那么准。
        parts.append(f"{_fmt_coord(a.lon, 'W', 'E', 4)},{_fmt_coord(a.lat, 'S', 'N', 4)}")
        parts.append(_int_or(a.count))
        parts.append(f"{a.density:.1f}" if a.density is not None else "-")
        t = (a.utc or "")
        parts.append(t[-9:-1] if t.endswith("Z") and len(t) >= 9 else "-")
    else:
        parts.append(f"{_fmt_coord(a.lon, 'W', 'E', 6)},{_fmt_coord(a.lat, 'S', 'N', 6)}")
        parts.append(_int_or(a.count))
        parts.append(f"{a.density:.2f}" if a.density is not None else "-")
        parts.append((a.utc or "-"))
        parts.append((a.site or "-").replace("|", "/"))

    return "|".join(parts)


@dataclass
class Encoded:
    """编码结果。"""

    text: str
    payload: bytes
    nbytes: int
    channel: str              # region | global
    limit_bytes: int
    compact: bool             # 是否走了裁剪分支
    dropped: list[str]        # 被裁掉的字段名，要如实报给用户
    crc: int

    @property
    def ok(self) -> bool:
        return self.nbytes <= self.limit_bytes

    @property
    def zh_chars(self) -> int:
        """按"汉字"口径估算的占用（每个汉字 2 字节），供界面写文案。"""
        return (self.nbytes + 1) // 2


def encode(a: Alert, *, channel: str = "region") -> Encoded:
    """把预警编码为短报文字符串。"""
    if channel not in ("region", "global"):
        raise ValueError(f"未知短报文通道：{channel!r}（可选 region / global）")
    if a.level not in LEVEL_ZH:
        raise ValueError(f"未知预警级别：{a.level!r}（可选 {'/'.join(LEVEL_ZH)}）")

    limit = GLOBAL_BYTES if channel == "global" else REGION_BYTES
    force_compact = channel == "global"

    attempts: list[tuple[bool, list[str]]] = []
    if force_compact:
        attempts.append((True, []))
    else:
        # 区域档：先试完整，再逐步裁剪
        attempts.append((False, []))
        attempts.append((False, ["点位名"]))

    last_err: Exception | None = None
    for compact, dropped in attempts:
        body = _build_body(a, compact=compact)
        if not force_compact and dropped:
            # 裁掉点位名：主体最后一段本来是 site，重拼时去掉
            body = "|".join(body.split("|")[:-1])
        payload = body.encode("utf-8", errors="replace")
        full = payload + b"*" + f"{crc16(payload):04X}".encode("ascii")
        if len(full) <= limit:
            return Encoded(
                text=full.decode("utf-8", errors="replace"),
                payload=payload, nbytes=len(full), channel=channel,
                limit_bytes=limit, compact=compact, dropped=dropped,
                crc=crc16(payload),
            )
        last_err = None

    raise MessageTooLong(
        f"预警内容在 {'全球' if channel == 'global' else '区域'}短报文的 "
        f"{limit} 字节（{GLOBAL_CHARS if channel == 'global' else REGION_CHARS} 汉字）"
        f"约束下仍放不下，已尝试裁剪。请缩短点位名或减少上报字段。"
    )


@dataclass
class Decoded:
    proto: str
    level: str
    level_zh: str
    lon: float | None
    lat: float | None
    count: int | None
    density: float | None
    utc: str
    site: str | None
    crc_ok: bool


def decode(text: str) -> Decoded:
    """解析一条短报文。"""
    s = (text or "").strip()
    if "*" in s:
        body, _, crc_s = s.rpartition("*")
        try:
            got = int(crc_s, 16)
        except ValueError:
            got = -1
        want = crc16(body.encode("utf-8", errors="replace"))
        crc_ok = (got == want)
    else:
        body, crc_ok = s, False

    parts = body.split("|")
    if len(parts) < 6:
        # 字段数都不够，按最保守的还原：能读到什么给什么
        return Decoded("", "", "", None, None, None, None, "", None, False)

    proto, level, coords = parts[0], parts[1], parts[2]
    rest = parts[3:]

    def _num(x, cast):
        if x in ("", "-"):
            return None
        try:
            return cast(x)
        except (TypeError, ValueError):
            return None

    lon = lat = None
    if "," in coords:
        lo, _, la = coords.partition(",")
        lon = _num(lo, float)
        lat = _num(la, float)

    count = _num(rest[0], int) if len(rest) > 0 else None
    density = _num(rest[1], float) if len(rest) > 1 else None
    utc = rest[2] if len(rest) > 2 else ""
    site = rest[3] if len(rest) > 3 else None

    return Decoded(
        proto=proto, level=level, level_zh=LEVEL_ZH.get(level, level or "—"),
        lon=lon, lat=lat, count=count, density=density,
        utc=utc, site=site, crc_ok=crc_ok,
    )
