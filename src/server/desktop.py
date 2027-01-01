"""桌面应用启动器：以原生窗口（WebView2）运行工作台。

用法：
    python server/desktop.py            原生窗口（pywebview），不可用时回退 Edge/Chrome 应用窗口
    python server/desktop.py --browser  跳过 pywebview，使用 Edge/Chrome 应用窗口
    python server/desktop.py --selfcheck  只启动服务，就绪后退出（退出码 0 表示成功）

打包运行（PyInstaller）时：输出目录与窗口数据写入用户目录，日志写入 app.log。
"""
from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

FROZEN = bool(getattr(sys, "frozen", False))


def user_data_dir() -> Path:
    """用户数据目录（输出文件、窗口存储、日志）。"""
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("APPDATA") or str(Path.home())
    d = Path(base) / "BDS-YOLO"
    d.mkdir(parents=True, exist_ok=True)
    return d


if FROZEN:
    _data = user_data_dir()
    os.environ.setdefault("APP_OUTPUT_DIR", str(_data / "output"))
    # 内嵌权重加入候选（外部 run 的权重仍优先）
    _bundled = ROOT / "weights" / "best.pt"
    if _bundled.is_file():
        _cur = os.environ.get("APP_EXTRA_WEIGHTS", "")
        os.environ["APP_EXTRA_WEIGHTS"] = (
            str(_bundled) + (";" + _cur if _cur else ""))
    # 无控制台模式下 stdout/stderr 为 None，重定向到日志文件避免 logging 报错
    if sys.stdout is None or sys.stderr is None:
        _log = open(_data / "app.log", "a", encoding="utf-8", buffering=1)
        if sys.stdout is None:
            sys.stdout = _log
        if sys.stderr is None:
            sys.stderr = _log


def free_port(preferred: int) -> int:
    """优先使用 preferred，被占用时改用系统分配的空闲端口。"""
    for port in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
        except OSError:
            continue
    raise RuntimeError("没有可用端口")


def wait_ready(url: str, timeout_s: float = 180.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:  # noqa: BLE001
            time.sleep(0.3)
    return False


def start_server(port: int):
    import uvicorn

    from server.main import app

    config = uvicorn.Config(
        app, host="127.0.0.1", port=port,
        log_level="warning", access_log=False,
    )
    server = uvicorn.Server(config)
    threading.Thread(target=server.run, daemon=True).start()
    return server


def find_browser() -> str | None:
    import shutil

    for name in ("msedge", "chrome"):
        exe = shutil.which(name)
        if exe:
            return exe
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    for exe in candidates:
        if Path(exe).is_file():
            return exe
    return None


def find_icon() -> str | None:
    for rel in ("server/static/icons/app.ico", "server/static/icons/icon-512.png"):
        p = ROOT / rel
        if p.is_file():
            return str(p)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="北斗 · 人群密度监测与踩踏预警系统 · 桌面应用启动器")
    ap.add_argument("--browser", action="store_true", help="跳过 pywebview，使用 Edge/Chrome 应用窗口")
    ap.add_argument("--selfcheck", action="store_true", help="服务就绪后立即退出（自检）")
    args = ap.parse_args()

    preferred = int(os.environ.get("APP_PORT", "8000") or 8000)
    port = free_port(preferred)
    os.environ["APP_PORT"] = str(port)

    server = start_server(port)
    url = f"http://127.0.0.1:{port}/"
    health = f"http://127.0.0.1:{port}/api/v1/health"
    if not wait_ready(health, timeout_s=180):
        print("[X] 服务未能在限定时间内就绪，退出。")
        return 2
    print(f"[ok] 服务已就绪：{url}")

    if args.selfcheck:
        server.should_exit = True
        return 0

    if not args.browser:
        try:
            import webview

            icon = find_icon()
            storage = user_data_dir() / "webview"
            webview.create_window(
                "北斗 · 人群密度监测与踩踏预警系统",
                url, width=1500, height=940, min_size=(1100, 700),
            )
            print("[i] 原生窗口已打开（pywebview）。")
            webview.start(
                private_mode=False,
                storage_path=str(storage),
                icon=icon,
            )
            return 0
        except Exception as exc:  # noqa: BLE001
            print(f"[i] pywebview 不可用（{exc.__class__.__name__}），改用浏览器应用窗口。")

    exe = find_browser()
    if exe:
        profile = Path(tempfile.gettempdir()) / f"bds_app_profile_{port}"
        profile.mkdir(parents=True, exist_ok=True)
        cmd = [exe,
               f"--app={url}",
               f"--user-data-dir={profile}",
               "--no-first-run", "--no-default-browser-check",
               "--window-size=1500,940"]
        print("[i] 应用窗口已打开（关闭窗口即停止服务）。")
        proc = subprocess.Popen(cmd)
        try:
            proc.wait()
        except KeyboardInterrupt:
            pass
        server.should_exit = True
        return 0

    webbrowser.open(url)
    print(f"[i] 已用默认浏览器打开：{url}")
    print("    服务保持运行，按 Ctrl+C 停止；如需独立窗口请安装 pywebview 或 Edge/Chrome")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
