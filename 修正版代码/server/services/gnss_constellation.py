"""星座构成统计：回答"这一次定位里，北斗出了多少力"。"""

from __future__ import annotations

# NMEA talker ID -> 星座。与前端 visual.js 的 TALKER 表保持同一口径，
# 避免同一颗卫星在北斗视图和星空图上被认成不同星座。
TALKER_ZH: dict[str, str] = {
    "BD": "北斗",
    "GB": "北斗",
    "GQ": "北斗",
    "GP": "GPS",
    "GL": "GLONASS",
    "GA": "Galileo",
    "GN": "多星座合并",
}

# 北斗的 talker 前缀集合（BD = 北斗二号/三号；GB/GQ 为兼容写法）
_BDS_PREFIXES = frozenset({"BD", "GB", "GQ"})


def build(satellites_detail: list[dict] | None,
          satellites_used: int | None,
          sentences: int = 0) -> dict:
    """统计星座构成。"""
    detail = satellites_detail or []

    visible: dict[str, int] = {}
    for s in detail:
        tk = str((s or {}).get("talker") or "").upper()
        if not tk:
            continue
        name = TALKER_ZH.get(tk, tk)
        visible[name] = visible.get(name, 0) + 1

    # talker 是否出现过分星座形式（BD/GP/GL/GA 而不是 GN）。
    # 全是 GN 的话，"北斗几颗"这个问题在当前数据下无解。
    split_known = any(
        str((s or {}).get("talker") or "").upper() not in ("", "GN")
        for s in detail
    )

    if not detail:
        # 一条 GSV 都没收到。此时连"可见"都不知道，更不用说构成。
        msg = ("未收到 GSV 卫星语句，" if sentences == 0
               else "已收到语句但其中没有 GSV，")
        msg += "无法统计星座构成。"
        return {
            "available": False,
            "visible_total": None,
            "visible_by_constellation": {},
            "beidou_visible": None,
            "beidou_share": None,
            "used_total": satellites_used,
            "used_by_constellation": None,
            "message": msg,
        }

    total = sum(visible.values())

    # 合并语句（GN）场景下，visible 里会有一个"多星座合并"桶，北斗单独为 0。
    # 这个 0 不是"没有北斗"，而是"拆不出来"。两者在界面上必须长得不一样：
    # 显示 0% 会被读成"这颗卫星都没搜到北斗"，是一个假陈述。
    if not split_known:
        return {
            "available": True,
            "visible_total": total,
            "visible_by_constellation": dict(sorted(visible.items(), key=lambda kv: (-kv[1], kv[0]))),
            "beidou_visible": None,          # 拆不出，不报 0
            "beidou_share": None,            # 同上：不给 0.0
            "used_total": satellites_used,
            "used_by_constellation": None,
            "message": ("卫星语句为多星座合并形式（GN），可见卫星里无法区分星座来源，"
                        "因此不给出北斗数量与占比。"),
        }

    beidou_visible = visible.get("北斗", 0)
    share = round(beidou_visible / total, 3) if total > 0 else None

    if beidou_visible == 0:
        msg = ("本次可见卫星中没有北斗卫星，若确认处于有北斗信号的环境，"
               "请检查模块是否启用了北斗星座。")
    else:
        msg = None

    return {
        "available": True,
        "visible_total": total,
        # 排序保证同一份数据每次输出顺序一致，便于比对与截图留证
        "visible_by_constellation": dict(sorted(visible.items(), key=lambda kv: (-kv[1], kv[0]))),
        "beidou_visible": beidou_visible,
        "beidou_share": share,
        "used_total": satellites_used,
        # 参与解算数不按星座拆：合并语句里没有这个信息
        "used_by_constellation": None,
        "message": msg,
    }
