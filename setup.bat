@echo off
setlocal EnableExtensions

rem ===========================================================================
rem  DO NOT RESAVE THIS FILE IN ANOTHER ENCODING.
rem  Keep it as ANSI / GBK (cp936) with CRLF line endings, and keep every real
rem  command ASCII-only (Chinese only inside echo / rem).
rem
rem  Why: cmd.exe decodes each batch line with the *current console code page*,
rem  which is 936 on Chinese Windows.  A UTF-8 copy (with or without BOM) gets
rem  its Chinese bytes split in half, so lines such as
rem      echo 正在创建虚拟环境 venv ...
rem  turn into bogus commands like
rem      '涘缓铏氭嫙鐜' is not recognized as an internal or external command
rem  LF-only line endings break it as well: cmd then glues several lines into
rem  one command.  Hence the code page is pinned to 936 below (and restored at
rem  the end), before the first Chinese line is printed.
rem ===========================================================================

rem ---------------------------------------------------------------------------
rem  【不要改这个文件的编码】
rem  本文件必须保存为 ANSI / GBK(cp936) 编码 + CRLF 换行。
rem  原因：cmd.exe 按“当前控制台代码页”逐行解码 .bat 文件，中文 Windows
rem  默认是 936(GBK)。若存成 UTF-8（带不带 BOM 都一样），中文字节会被 936
rem  拆断，命令行随之被切碎，于是出现
rem      '涘缓铏氭嫙鐜' 不是内部或外部命令
rem      '鍦ㄥ畨瑁?torch锛堟寜鏈夋棤' 不是内部或外部命令
rem  这类乱码报错。纯 LF 换行则会让 cmd 把多条命令粘成一行，同样报错。
rem  因此：所有“命令”只用 ASCII，中文只出现在 echo / rem 里；并且在第一条
rem  中文 echo 之前把代码页固定为 936（结束时再恢复）。
rem ---------------------------------------------------------------------------

set "OLDCP="
for /f "tokens=2 delims=:" %%a in ('chcp') do set "OLDCP=%%a"
set "OLDCP=%OLDCP: =%"
set "OLDCP=%OLDCP:.=%"
chcp 936 >nul 2>nul

cd /d "%~dp0"
title F5-TTS 语音编辑 - 安装

set "VENV=venv"
set "PY=%VENV%\Scripts\python.exe"
set "PY_CMD="
set "PY_FALLBACK="
set "PY_SUPPORTED="

echo ============================================================
echo  F5-TTS 语音编辑 - 安装依赖
echo  首次运行需要下载约 1.5GB（torch + F5-TTS 依赖），请耐心等待
echo ============================================================
echo.

rem 已有可用虚拟环境就直接复用，不再重复安装。
rem 只用“文件是否存在”判断，不去执行它：损坏的 python.exe 一旦被执行，
rem Windows 会弹出“无法运行此应用”的对话框，看起来就像安装卡住了。
if not exist "%PY%" goto no_venv
if not exist "%VENV%\pyvenv.cfg" goto no_venv
goto have_venv

rem 残留但不完整的 venv 先改名备份，否则后面每一步都会失败。
:no_venv
if not exist "%VENV%" goto find_python
echo 检测到不完整或损坏的虚拟环境，先改名备份为 venv.broken 再重新创建 ...
if exist "venv.broken" rmdir /s /q "venv.broken" >nul 2>nul
move /y "%VENV%" "venv.broken" >nul 2>nul

rem 优先挑 3.11 / 3.10（F5-TTS 支持这两个版本）；都不符合时用第一个能跑的并给出提示。
:find_python
call :check_py "py -3.11"
if defined PY_CMD goto python_found
call :check_py "py -3.10"
if defined PY_CMD goto python_found
call :check_py "python"
if defined PY_CMD goto python_found
call :check_py "py -3"
if defined PY_CMD goto python_found
if not defined PY_FALLBACK goto no_python
set "PY_CMD=%PY_FALLBACK%"
set "PY_SUPPORTED=0"

:python_found
call %PY_CMD% --version
if not "%PY_SUPPORTED%"=="1" echo [提示] 当前 Python 不是 3.10 / 3.11，F5-TTS 可能装不上或跑不起来，建议改用 3.10 或 3.11。

echo.
echo 正在创建虚拟环境 venv ...
call %PY_CMD% -m venv "%VENV%"
if errorlevel 1 goto venv_failed
if not exist "%PY%" goto venv_failed

:have_venv
echo 使用虚拟环境：%CD%\%VENV%
echo.

echo 正在升级 pip ...
"%PY%" -m pip install --upgrade pip --disable-pip-version-check
if not errorlevel 1 goto pip_ready
echo pip 升级失败，正在尝试修复 pip ...
"%PY%" -m ensurepip --upgrade
"%PY%" -m pip install --upgrade pip --disable-pip-version-check

:pip_ready
echo.
echo 正在安装 torch（按有无 NVIDIA 显卡自动选择）...
where nvidia-smi >nul 2>nul
if errorlevel 1 goto install_cpu

echo 检测到 NVIDIA 显卡，安装 CUDA 版 torch（推理更快）。
"%PY%" -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121 --disable-pip-version-check
if not errorlevel 1 goto torch_ready
echo CUDA 版 torch 安装失败，改为安装 CPU 版 ...
goto install_cpu

:install_cpu
echo 未检测到 NVIDIA 显卡，安装 CPU 版 torch（体积小，推理较慢）。
"%PY%" -m pip install torch==2.5.1 torchaudio==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu --disable-pip-version-check
if errorlevel 1 goto deps_failed

:torch_ready
echo.
echo 正在安装程序依赖 ...
"%PY%" -m pip install -r requirements.txt --disable-pip-version-check
if errorlevel 1 goto deps_failed
"%PY%" -m pip install f5-tts==1.2.0 --no-deps --disable-pip-version-check
if errorlevel 1 goto deps_failed

if exist "assets\icon.ico" if exist "assets\icon.png" goto icons_ready
echo.
echo 正在生成图标 ...
"%PY%" assets\make_icon.py

:icons_ready
echo.
echo ============================================================
echo  安装完成！双击 run.bat 即可启动程序。
echo  首次转写/修复时会自动下载所需模型；安装版可在“运行环境”页安装独立环境。
echo ============================================================
call :restore_cp
echo.
pause
exit /b 0

:check_py
rem %~1 形如 "py -3.11" / "python"：能跑就记为 PY_CMD（版本符合要求）
rem 或 PY_FALLBACK（能跑但版本不对，留作最后备选）。
rem 用 call 调用：如果 python 是 .bat/.cmd 垫片，不加 call 会把控制权交给它。
call %~1 --version >nul 2>nul
if errorlevel 1 exit /b 0
call %~1 -c "import sys; raise SystemExit(0 if sys.version_info[:2] in ((3,10),(3,11)) else 1)" >nul 2>nul
if errorlevel 1 (
  if not defined PY_FALLBACK set "PY_FALLBACK=%~1"
  exit /b 0
)
set "PY_CMD=%~1"
set "PY_SUPPORTED=1"
exit /b 0

:no_python
echo.
echo [错误] 未找到可用的 Python。
echo        请安装 Python 3.10 或 3.11，安装时勾选 "Add python.exe to PATH"，
echo        装好后重新运行 setup.bat。
echo.
echo        如果已经装好却仍提示找不到，多半是被 Microsoft Store 的
echo        应用执行别名拦截了：打开 设置 - 应用 - 高级应用设置 - 应用执行别名，
echo        把 python.exe / python3.exe 两个开关关掉，再重新运行 setup.bat。
call :restore_cp
echo.
pause
exit /b 1

:venv_failed
echo.
echo [错误] 创建虚拟环境失败。
echo        请确认磁盘空间充足，并且项目放在不含中文和空格的路径下
echo        （例如 D:\F5SpeechEdit），然后重新运行 setup.bat。
if exist "venv.broken" if not exist "%VENV%" move /y "venv.broken" "%VENV%" >nul 2>nul
call :restore_cp
echo.
pause
exit /b 1

:deps_failed
echo.
echo [错误] 依赖安装失败，请把上面的报错发给开发者。
call :restore_cp
echo.
pause
exit /b 1

:restore_cp
if defined OLDCP chcp %OLDCP% >nul 2>nul
exit /b 0
