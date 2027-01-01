# 北斗·改进YOLOv8m 推理后端镜像
# 构建上下文为「src/」（compose 中 context: ..）

# ---- 阶段 1：编译 Rust 局部密度库 ----
FROM rust:1.83-slim-bookworm AS rust-builder
WORKDIR /build
COPY rust_density /build/rust_density
RUN cd /build/rust_density && cargo build --release

# ---- 阶段 2：运行时 ----
FROM python:3.10-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    APP_PRELOAD_MODEL=true \
    LOCAL_DENSITY_LIB=/app/server/native/liblocal_density.so

WORKDIR /app

# opencv 运行时依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY server/requirements.txt /app/server/requirements.txt

# 先装 CPU 版 torch：pytorch 索引只取 wheel 本体（--no-deps），依赖从 PyPI 安装；
# 后续 ultralytics 安装时 torch 已满足，不会拉取 CUDA 版（GPU 部署可换用 cu128 源）
RUN pip install --no-cache-dir --no-deps torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --no-cache-dir filelock typing-extensions sympy networkx jinja2 fsspec
RUN pip install --no-cache-dir -r /app/server/requirements.txt

# 仅拷贝运行所需文件
COPY server /app/server
COPY custom_modules /app/custom_modules
COPY install_custom_modules.py custom_loss.py VisDrone.yaml /app/
COPY --from=rust-builder /build/rust_density/target/release/liblocal_density.so \
     /app/server/native/liblocal_density.so

EXPOSE 8000
CMD ["python", "server/run.py"]
