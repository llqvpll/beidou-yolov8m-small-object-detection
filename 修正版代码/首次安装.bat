@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

echo ============================================
echo  北斗识别辅助系统 - 首次安装（只需运行一次）
echo ============================================
echo.

set PYCMD=
set PYARGS=
where python >nul 2>nul && set PYCMD=python
if not defined PYCMD where py >nul 2>nul && set PYCMD=py&& set PYARGS=-3
if not defined PYCMD if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PYCMD=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PYCMD goto nopython

if not exist ".venv\Scripts\python.exe" (
  echo [1/3] 创建虚拟环境 .venv ...
  "%PYCMD%" %PYARGS% -m venv .venv
  if errorlevel 1 goto fail
) else (
  echo [1/3] 已存在虚拟环境 .venv，跳过创建
)

set "VPY=%~dp0.venv\Scripts\python.exe"

echo [2/3] 升级 pip ...
"%VPY%" -m pip install --upgrade pip

echo [3/3] 安装服务端依赖 server\requirements.txt ...
"%VPY%" -m pip install -r server\requirements.txt
if errorlevel 1 goto fail

echo.
echo [OK] 安装完成。
echo   1) 本机有 GPU 时，请按 server\requirements.txt 末尾注释安装对应 torch 版本
echo   2) 双击 启动应用.bat 即可打开桌面应用
echo.
pause
goto end

:nopython
echo [X] 未找到 Python。请安装 Python 3.10+ 并勾选 "Add python.exe to PATH"。
pause
goto end

:fail
echo [X] 安装失败，请检查网络后重试，或手动执行：
echo     python -m venv .venv
echo     .venv\Scripts\python -m pip install -r server\requirements.txt
pause
goto end

:end
endlocal

