"""北斗定位服务：对外提供定位帧，并把像素坐标换算到地理坐标。"""
from __future__ import annotations

import logging
import math

from ..config import Settings
from ..schemas.detection import BeidouInfo
from .gnss import GnssService

log = logging.getLogger("server.beidou")

# 1 度纬度对应的米数（WGS-84 平均子午线弧长）。经度方向要再乘 cos(纬度)。
M_PER_DEG_LAT = 111_320.0


class BeidouService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.gnss = GnssService(settings)

    # ------------------------------------------------------------ 生命周期
    def start(self) -> None:
        self.gnss.ensure_started()

    def stop(self) -> None:
        self.gnss.stop()

    def reload(self) -> BeidouInfo:
        """重新挑一次定位源，不重启服务。"""
        self.gnss.stop()
        self.gnss = GnssService(self.settings)
        self.gnss.ensure_started()
        return self.info()

    # ------------------------------------------------------------ 定位帧
    def info(self) -> BeidouInfo:
        """当前定位帧。没有有效定位时 ``lat/lon`` 为 None，不回退到演示坐标。"""
        return self.gnss.info()

    # ------------------------------------------------------------ 换算
    def gsd(self) -> tuple[float, bool, bool]:
        """``(米/像素, 是否已标定, 是否估算值)``。"""
        return self.settings.geo_gsd

    def enu(self, cx: float, cy: float, w: int, h: int) -> dict:
        """像素 -> 本地东-北坐标（米），以画面中心为原点。无需定位即可给出。"""
        gsd, calibrated, estimated = self.gsd()
        if gsd <= 0:
            return {"east_m": None, "north_m": None, "calibrated": False, "estimated": False}
        return {
            "east_m": round((cx - w / 2.0) * gsd, 2),
            "north_m": round(-(cy - h / 2.0) * gsd, 2),
            "calibrated": calibrated,
            "estimated": estimated,
        }

    def geo_map(self, cx: float, cy: float, w: int, h: int,
                fix: BeidouInfo | None = None) -> tuple[float | None, float | None]:
        """像素 -> ``(经度, 纬度)``。"""
        if fix is None:
            fix = self.gnss.info()
        if not fix.usable or fix.lat is None or fix.lon is None:
            return None, None
        gsd, _calibrated, _estimated = self.gsd()
        if gsd <= 0:
            return None, None

        d = self.enu(cx, cy, w, h)
        dlat = d["north_m"] / M_PER_DEG_LAT
        cos_lat = math.cos(math.radians(fix.lat))
        # 极区附近 cos->0 会把经度放大到无意义，直接不给
        if cos_lat < 1e-6:
            return None, None
        dlon = d["east_m"] / (M_PER_DEG_LAT * cos_lat)
        # 保留 7 位小数（≈1 cm）：6 位小数的量化误差约 0.1 m，
        # 而 GSD 取 0.021 m/px 时一个像素才 2 cm，四舍五入就把分辨率吃掉了。
        return round(fix.lon + dlon, 7), round(fix.lat + dlat, 7)
