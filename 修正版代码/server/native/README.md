# server/native — 本地加速库目录

`local_density.dll`（Windows）/ `liblocal_density.so`（Linux）/ `liblocal_density.dylib`（macOS）
是 `修正版代码/rust_density/` 的编译产物，供 `server/services/local_density.py` 通过
`ctypes` 加载，用于局部人群密度的实时计算。

- **没有这个文件也能运行**：`local_density.py` 会自动回退到等价的纯 Python 实现（较慢）。
- 重新生成（项目路径含中文也安全）：
  ```bash
  cd 修正版代码/rust_density
  python build.py
  ```
- 也可以手动指定路径：环境变量 `LOCAL_DENSITY_LIB=/abs/path/to/local_density.dll`。

构建产物属于二进制，按仓库 `.gitignore` 约定不纳入版本库；请在本机构建。
