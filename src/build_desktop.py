"""打包桌面应用（PyInstaller onedir）：生成可双击运行的 BDS-YOLO.exe。

用法：
  python build_desktop.py                   轻量版（不含 torch/ultralytics，演示模式）
  python build_desktop.py --mode full       完整版（包含推理依赖，体积较大）
  python build_desktop.py --out-dir D:/dist 指定输出根目录

输出：<out-dir>/BDS-YOLO/BDS-YOLO.exe（默认 out-dir 为用户目录下的 Programs）。
依赖：pip install pyinstaller pywebview；完整版另需 ultralytics、torch。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SRC = Path(__file__).resolve().parent


def _default_out_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(base) / "Programs"


def _find_icon() -> Path:
    ico = SRC / "server" / "static" / "icons" / "app.ico"
    if ico.is_file():
        return ico
    png = SRC / "server" / "static" / "icons" / "icon-512.png"
    if png.is_file():
        from PIL import Image

        im = Image.open(png).convert("RGBA")
        im.save(ico, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])
        return ico
    raise SystemExit("未找到应用图标（server/static/icons/icon-512.png）")


def _find_weights() -> Path | None:
    """定位要内嵌的权重：优先 src/weights/best.pt，其次 APP_WEIGHTS、训练产物默认位置。"""
    candidates: list[Path] = [SRC / "weights" / "best.pt"]
    env_w = (os.environ.get("APP_WEIGHTS") or "").strip()
    if env_w:
        candidates.append(Path(env_w))
    for run in ("visdrone_v4", "visdrone_v3", "visdrone_v2", "visdrone_v1"):
        candidates.append(Path("C:/yolo_runs/train") / run / "weights" / "best.pt")
    for c in candidates:
        if c.is_file():
            return c
    return None


def _find_native_dll() -> Path | None:
    native = SRC / "server" / "native"
    for name in ("local_density.dll", "liblocal_density.so", "liblocal_density.dylib"):
        p = native / name
        if p.is_file():
            return p
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="打包桌面应用（PyInstaller onedir）")
    ap.add_argument("--mode", choices=("lite", "full"), default="lite",
                    help="lite=不含推理依赖（演示模式）；full=包含 torch/ultralytics")
    ap.add_argument("--name", default="BDS-YOLO", help="可执行文件与目录名")
    ap.add_argument("--out-dir", default=None, help="输出根目录（默认 %%LOCALAPPDATA%%/Programs）")
    ap.add_argument("--console", action="store_true", help="保留控制台窗口（调试用）")
    ap.add_argument("--no-clean", action="store_true", help="不清理上一次构建缓存")
    args = ap.parse_args()

    launcher = SRC / "launcher.py"
    static_dir = SRC / "server" / "static"
    custom_modules = SRC / "custom_modules"
    icon = _find_icon()
    out_root = Path(args.out_dir) if args.out_dir else _default_out_dir()
    out_root.mkdir(parents=True, exist_ok=True)
    work_dir = Path(tempfile.gettempdir()) / "bds_pyinstaller_build"
    work_dir.mkdir(parents=True, exist_ok=True)

    weights = _find_weights()
    native_dll = _find_native_dll()

    py_args: list[str] = [
        str(launcher),
        "--name", args.name,
        "--noconfirm",
        "--onedir",
        "--paths", str(SRC),
        "--distpath", str(out_root),
        "--workpath", str(work_dir),
        "--specpath", str(work_dir),
        "--icon", str(icon),
        "--add-data", f"{static_dir}{os.pathsep}server/static",
        "--add-data", f"{custom_modules}{os.pathsep}custom_modules",
        "--hidden-import", "server.main",
        "--collect-submodules", "uvicorn",
        "--collect-all", "webview",
        "--collect-all", "pythonnet",
        "--collect-all", "clr_loader",
        "--collect-all", "certifi",
    ]
    if not args.console:
        py_args.append("--windowed")
    if not args.no_clean:
        py_args.append("--clean")
    if native_dll is not None:
        py_args += ["--add-data", f"{native_dll}{os.pathsep}server/native"]
    if weights is not None:
        py_args += ["--add-data", f"{weights}{os.pathsep}weights"]

    if args.mode == "full":
        py_args += ["--collect-all", "ultralytics"]
    else:
        for mod in ("torch", "torchvision", "torchaudio", "ultralytics", "cv2",
                    "scipy", "pandas", "matplotlib", "sympy", "sklearn", "IPython"):
            py_args += ["--exclude-module", mod]

    print(f"[build] 模式：{args.mode}")
    print(f"[build] 输出目录：{out_root}")
    print(f"[build] 内嵌权重：{weights or '无（首次启动走默认路径或演示模式）'}")
    print(f"[build] Rust 库：{native_dll or '无（使用 Python 回退）'}")
    print("[build] 开始执行 PyInstaller ...", flush=True)

    proc = subprocess.run([sys.executable, "-m", "PyInstaller", *py_args], cwd=str(SRC))
    if proc.returncode != 0:
        print(f"[build] 失败，返回码 {proc.returncode}")
        return proc.returncode

    exe = out_root / args.name / f"{args.name}.exe"
    if not exe.exists():
        exe = out_root / args.name / args.name
    print(f"[build] 完成：{exe}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
