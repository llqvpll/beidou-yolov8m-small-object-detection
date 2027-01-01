# server/native

此目录存放 `rust_density/` 编译出的动态库，供 `server/services/local_density.py` 通过 ctypes 加载。

文件名：

- Windows: `local_density.dll`
- Linux: `liblocal_density.so`
- macOS: `liblocal_density.dylib`

没有该文件时，`local_density.py` 会使用等价的 Python 实现。

重新生成：

```bash
cd 修正版代码/rust_density
python build.py
```

也可以设置环境变量 `LOCAL_DENSITY_LIB` 直接指定库路径。编译产物未纳入版本库。
