"""一键安装：把自定义模块写入 ultralytics 源码。"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from custom_modules.installer import install, is_installed  # noqa: E402


if __name__ == "__main__":
    if is_installed():
        print("[install] 已安装，无需重复操作。")
        sys.exit(0)
    install()
