"""桌面窗口启动器：把 Web 工作台当作本机应用运行。

用法：
    python server/desktop.py            # 原生窗口（pywebview），失败则 Edge/Chrome 应用窗口
    python server/desktop.py --browser  # 跳过 pywebview，直接用 Edge/Chrome 应用窗口
    python server/desktop.py --selfcheck# 只启动服务并等待就绪后退出（自检用）

行为：
1. 在 127.0.0.1 上挑一个空闲端口启动 FastAPI（后台线程，模型懒加载）；
2. 优先用 pywebview 开原生窗口（pip install pywebview）；
3. 没有原生窗口能力时，用 Edge/Chrome 的 --app 模式开独立窗口
   （独立 user-data-dir，窗口关闭即退出服务）；
4. 都不行时退回默认浏览器，Ctrl+C 停止服务。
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


def free_port(preferred: int) -> int:
    """优先用 preferred，被占用则换一个随机空闲端口。"""
    for port in (preferred, 0):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("127.0.0.1", port))
                return s.getsockname()[1]
        except OSError:
            continue
    raise RuntimeError("没有可用端口")


def wait_ready(url: str, timeout_s: float = 120.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2):
                return True
        except Exception:
            time.sleep(0.3)
    return False


def start_server(port: int):
    import uvicorn

    config = uvicorn.Config(
        "server.main:app", host="127.0.0.1", port=port,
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


def main() -> int:
    ap = argparse.ArgumentParser(description="北斗识别 · 桌面窗口启动器")
    ap.add_argument("--browser", action="store_true", help="跳过 pywebview，用 Edge/Chrome 应用窗口")
    ap.add_argument("--selfcheck", action="store_true", help="服务就绪后立即退出（自检）")
    args = ap.parse_args()

    preferred = int(os.environ.get("APP_PORT", "8000") or 8000)
    port = free_port(preferred)
    os.environ["APP_PORT"] = str(port)

    server = start_server(port)
    url = f"http://127.0.0.1:{port}/"
    health = f"http://127.0.0.1:{port}/api/v1/health"
    if not wait_ready(health, timeout_s=120):
        print("[X] 服务未能在 120s 内就绪，退出。")
        return 2
    print(f"[ok] 服务已就绪：{url}")

    if args.selfcheck:
        server.should_exit = True
        return 0

    if not args.browser:
        try:
            import webview  # noqa: BLE001

            webview.create_window(
                "北斗 · 改进YOLOv8m 小目标识别辅助系统",
                url, width=1500, height=940, min_size=(1100, 700),
            )
            print("[i] 原生窗口已打开（pywebview）。")
            webview.start()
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
    print("    服务保持运行，按 Ctrl+C 停止；如需独立窗口请安装 Edge/Chrome 或 pip install pywebview")
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        server.should_exit = True
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
