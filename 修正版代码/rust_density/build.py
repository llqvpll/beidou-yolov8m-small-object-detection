"""一键构建 Rust 局部密度库并复制到 server/native/。"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent          # 修正版代码/rust_density
NATIVE = HERE.parent / "server" / "native"      # 修正版代码/server/native


def _is_ascii(p: Path) -> bool:
    try:
        str(p).encode("ascii")
        return True
    except UnicodeEncodeError:
        return False


def _target_dir() -> Path:
    env = os.environ.get("CARGO_TARGET_DIR")
    if env:
        return Path(env)
    if _is_ascii(HERE):
        return HERE / "target"
    # 路径含中文：换到 ASCII 目录（优先系统临时目录，仍非 ASCII 则 C:/rs_target）
    tmp = Path(tempfile.gettempdir()) / "local_density_target"
    if not _is_ascii(tmp):
        tmp = Path("C:/rs_target")
    return tmp


def _lib_filename() -> str:
    if sys.platform.startswith("win"):
        return "local_density.dll"
    if sys.platform == "darwin":
        return "liblocal_density.dylib"
    return "liblocal_density.so"


def main() -> int:
    cargo = shutil.which("cargo")
    if not cargo:
        # 常见位置兜底（Windows 下 .cargo/bin 不一定在 PATH）
        cand = Path.home() / ".cargo" / "bin" / ("cargo.exe" if os.name == "nt" else "cargo")
        if cand.is_file():
            cargo = str(cand)
        else:
            print("未找到 cargo：请先安装 Rust（https://rustup.rs/），或直接使用 Python 回退。")
            return 1

    env = dict(os.environ)
    target = _target_dir()
    env["CARGO_TARGET_DIR"] = str(target)
    print(f"[build] cargo = {cargo}")
    print(f"[build] CARGO_TARGET_DIR = {target}")

    if "--test" in sys.argv:
        r = subprocess.run([cargo, "test"], cwd=str(HERE), env=env)
        if r.returncode != 0:
            print("[build] cargo test 失败")
            return r.returncode

    r = subprocess.run([cargo, "build", "--release"], cwd=str(HERE), env=env)
    if r.returncode != 0:
        print("[build] cargo build --release 失败")
        return r.returncode

    name = _lib_filename()
    built = target / "release" / name
    if not built.is_file():
        print(f"[build] 未找到构建产物：{built}")
        return 2

    NATIVE.mkdir(parents=True, exist_ok=True)
    dst = NATIVE / name
    shutil.copy2(built, dst)
    print(f"[build] OK -> {dst} ({dst.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
