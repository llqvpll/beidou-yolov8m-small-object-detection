"""模型导出：把训练好的权重导出为 ONNX / TensorRT / OpenVINO / TorchScript。

用法：
  python export_model.py --weights C:/yolo_runs/train/visdrone_v4/weights/best.pt --format onnx
  python export_model.py --weights ... --format onnx --half --dynamic --simplify
  python export_model.py --weights ... --format engine --device 0        # TensorRT
  python export_model.py --weights ... --format onnx --int8               # INT8 量化

说明：
  - 导出前需已运行 install_custom_modules.py，自定义模块才能被正确解析；
  - 默认导出到 <权重目录>/export/，可用 --out 指定；
  - 导出后用环境变量 APP_WEIGHTS 指向导出文件，服务端会自动用对应后端加载；
  - TensorRT engine 与导出机器的 GPU / 驱动 / TensorRT 版本绑定，不可跨机拷贝。
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

FORMATS = ("onnx", "engine", "openvino", "torchscript")


def main() -> int:
    ap = argparse.ArgumentParser(description="导出改进 YOLOv8m 模型为部署格式")
    ap.add_argument("--weights", required=True, help="训练好的 .pt 权重路径")
    ap.add_argument("--format", default="onnx", choices=FORMATS, help="导出格式（默认 onnx）")
    ap.add_argument("--imgsz", type=int, default=640, help="导出输入尺寸（默认 640）")
    ap.add_argument("--half", action="store_true", help="FP16（需 GPU）")
    ap.add_argument("--int8", action="store_true", help="INT8 量化（需校准数据）")
    ap.add_argument("--dynamic", action="store_true", help="动态 batch / 尺寸（ONNX）")
    ap.add_argument("--simplify", action="store_true", help="ONNX 图简化")
    ap.add_argument("--opset", type=int, default=12, help="ONNX opset 版本（默认 12）")
    ap.add_argument("--device", default=None, help="导出设备，如 0 或 cpu")
    ap.add_argument("--out", default=None, help="导出目录（默认 <权重目录>/export）")
    args = ap.parse_args()

    weights = Path(args.weights)
    if not weights.is_file():
        print(f"[ERROR] 权重不存在：{weights}", file=sys.stderr)
        return 2
    try:
        from ultralytics import YOLO
    except Exception as e:  # noqa: BLE001
        print(f"[ERROR] 未安装 ultralytics：{e}", file=sys.stderr)
        return 2

    out_dir = Path(args.out) if args.out else weights.parent / "export"
    out_dir.mkdir(parents=True, exist_ok=True)

    kwargs: dict = {"format": args.format, "imgsz": args.imgsz}
    if args.format == "onnx":
        kwargs.update(
            half=args.half, int8=args.int8, dynamic=args.dynamic,
            simplify=args.simplify, opset=args.opset,
        )
    elif args.format == "engine":
        kwargs.update(half=args.half)
    if args.device is not None:
        kwargs["device"] = args.device

    print(f"[INFO] 载入权重：{weights}")
    model = YOLO(str(weights))
    print(f"[INFO] 开始导出 format={args.format} imgsz={args.imgsz} ...")
    result = model.export(**kwargs)

    result_path = Path(str(result))
    if result_path.is_file() and result_path.parent.resolve() != out_dir.resolve():
        target = out_dir / result_path.name
        shutil.copy2(result_path, target)
        result_path = target
    print(f"[OK] 导出完成：{result_path}")

    if args.format == "onnx":
        print("\n使用方式：")
        print("  1) 服务端：设置环境变量 APP_WEIGHTS 指向导出的 .onnx 文件后启动")
        print("  2) 命令行：yolo predict model=<导出文件> source=<图片或视频>")
    elif args.format == "engine":
        print("\n提示：TensorRT engine 与导出机器的 GPU / 驱动 / TensorRT 版本绑定，不可跨机拷贝。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
