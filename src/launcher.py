"""桌面应用打包入口（PyInstaller 使用）。

源码运行时请使用 `python server/desktop.py` 或 `启动应用.bat`。
"""
from __future__ import annotations

import sys
from pathlib import Path


def _bootstrap() -> None:
    # 打包后资源根目录为 sys._MEIPASS（onedir 下即 _internal），源码运行时为 src/
    root = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def main() -> int:
    _bootstrap()
    from server import desktop
    return desktop.main()


if __name__ == "__main__":
    raise SystemExit(main())
