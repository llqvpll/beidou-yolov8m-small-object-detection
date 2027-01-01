"""定位精度档位与时间基准：把"有定位"细化为"哪种精度的定位"。"""

from __future__ import annotations

from dataclasses import dataclass

# 差分龄期（秒）超过这个值就不再认为是"实时差分"。
# 30 秒是 RTK/差分服务的常见龄期上限：星基增强（SBAS）的改正数有效期通常按
# 十几秒到几十秒计，超过之后改正数已经不反映当前的电离层/对流层状态。
DGPS_AGE_LIMIT_S = 30.0

# 档位由粗到细。数值本身无意义，只用于比较优劣，避免前端按字符串比较。
TIER_ORDER = ("none", "single", "sbas", "ppp", "float", "fixed")


@dataclass(frozen=True)
class AccuracyTier:
    """一个精度档位的判定结果。"""

    key: str
    zh: str
    level_m: float | None
    detail: str


# 各档位的系统能力量级。数字来源：《新时代的中国北斗》白皮书（2022-11）与
# NMEA 定位质量的标准含义。这里是"系统能力"，不是"本机实测精度"。
_SINGLE = AccuracyTier(
    "single", "单点定位", 9.0,
    "北斗公开服务全球水平定位精度优于 9 m（系统能力）；单点解无外部改正",
)
_SBAS = AccuracyTier(
    "sbas", "星基增强", 1.0,
    "北斗星基增强服务面向中国及周边提供 Ⅰ 类精密进近；米级",
)
_PPP = AccuracyTier(
    "ppp", "精密单点定位", 0.3,
    "北斗精密单点定位服务水平优于 30 cm（系统能力）；收敛需数十分钟",
)
_FLOAT = AccuracyTier(
    "float", "RTK 浮点解", 0.5,
    "载波相位差分为浮点解，模糊度未固定，通常分米级",
)
_FIXED = AccuracyTier(
    "fixed", "RTK 固定解", 0.02,
    "载波相位差分为固定解；实时厘米级，定位精度最高的可用档位",
)


def _tier_by_key(key: str) -> AccuracyTier | None:
    for t in (_SINGLE, _SBAS, _PPP, _FLOAT, _FIXED):
        if t.key == key:
            return t
    return None


def classify(
    *,
    usable: bool,
    source: str,
    fix_quality: int | None,
    mode: str | None,
    dgps_age: float | None = None,
) -> tuple[str | None, str | None]:
    """判定精度档位，返回 ``(档位 key, 说明)``。"""
    if source == "mock":
        return None, "当前为模拟定位源，不评价精度档位。"
    if not usable:
        return None, "未取得有效定位解，无法评价精度档位。"

    # fix_quality -> 档位候选
    fq_tier: AccuracyTier | None = None
    if fix_quality == 4:
        fq_tier = _FIXED
    elif fix_quality == 5:
        fq_tier = _FLOAT
    elif fix_quality == 2:
        fq_tier = _SBAS
    elif fix_quality in (1, 3):
        fq_tier = _SINGLE

    # RMC mode -> 档位候选（R/F 只有载波相位解才会出现，比 fix_quality 更可信）
    mode_tier: AccuracyTier | None = None
    m = (mode or "").strip().upper()
    if m == "R":
        mode_tier = _FIXED
    elif m == "F":
        mode_tier = _FLOAT
    elif m == "D":
        mode_tier = _SBAS
    elif m == "A":
        mode_tier = _SINGLE
    elif m in ("N", ""):
        mode_tier = None

    if fq_tier is None and mode_tier is None:
        return None, (f"定位质量字段为 {fix_quality!r}，不在已知档位内，"
                      "无法判定精度，请核对模块输出格式。")

    # 取两者中更粗的：宁可低估精度，不可高估
    if fq_tier is None:
        tier = mode_tier
    elif mode_tier is None:
        tier = fq_tier
    else:
        tier = fq_tier if TIER_ORDER.index(fq_tier.key) <= TIER_ORDER.index(mode_tier.key) else mode_tier

    assert tier is not None

    # 差分类解：龄期太大就降档。这条是"看起来正常、其实是错的"最典型的一种：
    # 模块仍然报 RTK 固定解，但改正数已经是几分钟前的了。
    if tier.key in ("sbas", "ppp", "float", "fixed"):
        if dgps_age is None:
            return tier.key, (f"{tier.zh}（差分龄期未知）。"
                              f"{tier.detail}")
        if dgps_age > DGPS_AGE_LIMIT_S:
            downgraded = _SINGLE
            return downgraded.key, (
                f"模块报 {tier.zh}，但差分龄期已达 {dgps_age:.0f} 秒"
                f"（超过 {DGPS_AGE_LIMIT_S:.0f} 秒），改正数已过期，"
                f"按 {downgraded.zh} 计。请检查差分数据链路。"
            )
        return tier.key, f"{tier.zh}（差分龄期 {dgps_age:.0f} 秒）。{tier.detail}"

    return tier.key, tier.detail


def tier_zh(key: str | None) -> str | None:
    """档位 key -> 中文名。None 原样返回 None（不给默认档位）。"""
    if key is None:
        return None
    t = _tier_by_key(key)
    return t.zh if t else None


def tier_level_m(key: str | None) -> float | None:
    """档位 key -> 该档位的典型水平精度量级（米）。未知档位返回 None。"""
    if key is None:
        return None
    t = _tier_by_key(key)
    return t.level_m if t else None
