# Kaggle 训练操作说明

本地显存不足以运行 imgsz=1024 的完整训练时，可在 Kaggle 上完成 v1 至 v4 的正式训练。Kaggle 每周提供约 30 小时免费 GPU（P100 16GB 或 T4×2），无需绑定支付方式。

## 0 本机准备

需要上传两类文件：代码包与数据集。

### 0.1 代码包

将 `src` 目录打包为 zip（排除 `runs/` 与 `yolov8m.pt`）：

```bash
# 在 src 的上一级目录执行
python -c "
import os, zipfile
src = r'src'
skip_dirs = {'runs', '__pycache__', '冒烟测试数据集'}
skip_files = {'yolov8m.pt'}
with zipfile.ZipFile('src.zip', 'w', zipfile.ZIP_DEFLATED) as z:
    for root, dirs, files in os.walk(src):
        dirs[:] = [d for d in dirs if d not in skip_dirs]
        for f in files:
            if f in skip_files or f.endswith('.pyc'):
                continue
            p = os.path.join(root, f)
            z.write(p, os.path.relpath(p, '.'))
print('ok')
"
```

### 0.2 数据集

先将 VisDrone 标注转换为 YOLO 格式：

```bash
python visdrone2yolo.py --src D:/datasets/VisDrone2019-DET --dst D:/datasets/VisDrone --mode copy
```

Kaggle 数据集上传后为只读，且要求保留目录结构，因此使用 `--mode copy` 生成 `images/` 与 `labels/` 后整体打包；使用 `symlink` 会得到失效链接。将 `D:/datasets/VisDrone` 压缩为 zip（原始约 1.5GB）。

如 Kaggle 上已有其他用户上传的 VisDrone，可通过 Add Input 添加，但需确认已为 YOLO 格式，否则仍需自行转换。

## 1 创建 Kaggle 数据集

1. 打开 `https://www.kaggle.com/datasets`，选择 New Dataset。
2. 上传 `VisDrone.zip`（或整个 `VisDrone` 文件夹），标题填 `visdrone-yolo`，创建。
3. 同样创建 `yolov8m-code`，上传 `src.zip`。

上传后解压到 `/kaggle/input/<数据集名>/`，zip 内顶层目录保留。

## 2 创建 Notebook 并启用 GPU

1. 打开 `https://www.kaggle.com/code`，选择 New Notebook。
2. 右侧 Settings：Accelerator 选择 `GPU P100` 或 `GPU T4 x2`；Internet 设为 `On`（安装依赖需要）；Persistence 可选 `Files only`。
3. 右侧 Add Input 添加 `visdrone-yolo` 与 `yolov8m-code`。

## 3 Notebook 单元

### Cell 1 安装依赖

```python
!pip install -q ultralytics==8.4.148
import ultralytics, torch
print('ultralytics', ultralytics.__version__)
print('torch', torch.__version__, '| cuda:', torch.cuda.is_available())
assert torch.cuda.is_available(), '没有 GPU，检查 Settings 中的 Accelerator'
```

### Cell 2 复制代码到可写目录

`/kaggle/input` 为只读目录，需复制到 `/kaggle/working` 后才能写入补丁与训练输出。

```python
import shutil, os, sys
SRC = '/kaggle/input/yolov8m-code/src'
WORK = '/kaggle/working/src'
if os.path.exists(WORK):
    shutil.rmtree(WORK)
shutil.copytree(SRC, WORK)
os.chdir(WORK)
sys.path.insert(0, WORK)
!ls
```

### Cell 3 设置数据集路径、注册模块、自检

```python
DATA = '/kaggle/input/visdrone-yolo/VisDrone'
yaml_path = '/kaggle/working/src/VisDrone.yaml'
txt = open(yaml_path).read()
import re
txt = re.sub(r'^path:.*$', f'path: {DATA}', txt, flags=re.M)
open(yaml_path, 'w').write(txt)
print(txt[:400])
```

```python
!python install_custom_modules.py
!python test_modules.py
```

`test_modules.py` 全部通过后再继续。`v1` 与 `v2` 为四尺度，`v3` 与 `v4` 为三尺度，输出中的检测尺度需对应一致。

### Cell 4 获取预训练权重

```python
!cd /kaggle/working/src && python -c "from ultralytics.utils.downloads import safe_download; safe_download('https://github.com/ultralytics/assets/releases/download/v8.4.0/yolov8m.pt', file='yolov8m.pt')"
!ls -la /kaggle/working/src/yolov8m.pt
```

### Cell 5 运行消融

```python
import os
os.environ['POLARS_SKIP_CPU_CHECK'] = '1'
os.chdir('/kaggle/working/src')
!python train_v8.py --variant v1 --project /kaggle/working/runs --name visdrone_v1
```

输出目录需放在 `/kaggle/working`，否则会话结束后不会保留。

Kaggle 单次会话上限为 12 小时，200 epoch、imgsz=1024 在 P100 上通常无法完成一个变体。可选方案：

- 降低配置（建议优先）：每组 100 epoch、imgsz 800、batch 8。

  ```python
  !python train_v8.py --variant v1 --epochs 100 --imgsz 800 --batch 8 \
      --project /kaggle/working/runs --name visdrone_v1
  ```

- 断点续训：`train_v8.py` 未内置 `--resume`（每次按 yaml 重新建图）。如需续训，可改用 ultralytics 原生方式：

  ```python
  from ultralytics import YOLO
  m = YOLO('/kaggle/working/runs/train/visdrone_v1/weights/last.pt')
  m.train(resume=True)
  ```

- 更简单的做法：一次会话只运行一个变体，完成后立即导出 `best.pt` 与 `results.csv`。

四个变体的超参必须一致，建议按顺序循环运行并逐组导出结果：

```python
import shutil, os
for v in ['v1', 'v2', 'v3', 'v4']:
    print('='*20, v, '='*20)
    !python train_v8.py --variant {v} --epochs 100 --imgsz 800 --batch 8 \
        --project /kaggle/working/runs --name visdrone_{v}
    src = f'/kaggle/working/runs/train/visdrone_{v}'
    for f in ['results.csv', 'results.png', 'weights/best.pt', 'weights/last.pt']:
        p = os.path.join(src, f)
        if os.path.exists(p):
            print('keep', p)
```

## 4 导出结果

`/kaggle/working` 中的文件在 Notebook 关闭后保留，可下载：

- `runs/train/visdrone_v*/results.csv`：每个 epoch 的 loss、mAP50、mAP50-95
- `runs/train/visdrone_v*/weights/best.pt`：验证与推理使用
- `args.yaml`：超参记录，用于确认四组配置一致

```python
import shutil
shutil.make_archive('/kaggle/working/results_all', 'zip', '/kaggle/working/runs')
# 在 Output 面板下载 results_all.zip
```

## 5 常见问题

| 现象 | 原因与处理 |
|---|---|
| `ValueError: Invalid CUDA 'device=0' requested` | 未开启 Accelerator。在 Settings 中选择 GPU |
| 添加 Input 后仍报 `ModuleNotFoundError` | 自定义模块补丁未执行。先运行 `install_custom_modules.py`，修改源码后需新进程生效 |
| `No labels found` 或 mAP 恒为 0 | `VisDrone.yaml` 的 `path` 不正确，或数据集未转换为 YOLO 格式；先运行 `visdrone2yolo.py` |
| `[ERROR] ... repeat_modules` | `install_custom_modules.py` 未执行，或 ultralytics 版本不符（使用 8.4.148） |
| 磁盘满或会话被终止 | `/kaggle/working` 配额 20GB。每组结束后删除中间产物（`train_batch*.jpg`、`epoch*.pt`） |
| 训练中断后 `results.csv` 写入失败 | 开启 Internet 后网络中断可能影响写入，关键结果及时打包 |

## 6 备选平台

| 平台 | 额度 | 说明 |
|---|---|---|
| Kaggle | 30 h/周，P100 16GB | 无需绑卡，单会话 12 小时 |
| AutoDL | 新人券或按量付费 | 国内直连，提供 T4、3090 等 |
| Colab | 免费 T4 | 适合调试，长任务稳定性较低 |
| ModelScope 创空间 | 免费 GPU 额度 | 国内平台，适合短期实验 |

四组消融的算力需求：每组 100 epoch、imgsz 800 在 P100 上约 6 至 10 小时，Kaggle 每周额度可完成一轮完整实验。
