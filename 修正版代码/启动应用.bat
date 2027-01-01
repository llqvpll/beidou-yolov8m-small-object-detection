@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

set PYCMD=
set PYARGS=
if exist "%~dp0.venv\Scripts\python.exe" set "PYCMD=%~dp0.venv\Scripts\python.exe"
if not defined PYCMD where python >nul 2>nul && set PYCMD=python
if not defined PYCMD where py >nul 2>nul && set PYCMD=py&& set PYARGS=-3
if not defined PYCMD if exist "%LOCALAPPDATA%\Programs\Python\Python310\python.exe" set "PYCMD=%LOCALAPPDATA%\Programs\Python\Python310\python.exe"
if not defined PYCMD goto nopython

echo 启动北斗识别桌面应用...
"%PYCMD%" %PYARGS% server\desktop.py %*
goto end

:nopython
echo [X] 未找到 Python。请安装 Python 3.10+ 并勾选 "Add python.exe to PATH"，然后先双击 首次安装.bat。
pause
goto end

:end
endlocal
