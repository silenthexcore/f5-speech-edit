@echo off
setlocal EnableExtensions

rem ===========================================================================
rem  DO NOT RESAVE THIS FILE IN ANOTHER ENCODING (see the header of setup.bat).
rem  Keep it as ANSI / GBK (cp936) with CRLF line endings, and keep every real
rem  command ASCII-only: cmd.exe decodes batch lines with the console code page
rem  (936 on Chinese Windows), so a UTF-8 copy produces mojibake errors.
rem ===========================================================================

set "OLDCP="
for /f "tokens=2 delims=:" %%a in ('chcp') do set "OLDCP=%%a"
set "OLDCP=%OLDCP: =%"
set "OLDCP=%OLDCP:.=%"
chcp 936 >nul 2>nul

cd /d "%~dp0"
title F5-TTS 语音编辑 - 打包安装程序

set "PY=venv\Scripts\python.exe"

if not exist "%PY%" (
  echo 请先运行 setup.bat 安装依赖。
  call :restore_cp
  echo.
  pause
  exit /b 1
)

echo ============================================================
echo  第 1 步 / 2：安装或升级打包工具
echo ============================================================
"%PY%" -m pip install --upgrade pyinstaller --disable-pip-version-check
if errorlevel 1 goto pip_failed

echo.
echo ============================================================
echo  第 2 步 / 2：用 PyInstaller 生成程序目录 dist\F5SpeechEdit
echo  （瘦客户端只打包界面壳，约 1-3 分钟）
echo ============================================================
if exist "build" rmdir /s /q "build"
if exist "dist" rmdir /s /q "dist"
"%PY%" -m PyInstaller f5_edit.spec --noconfirm
if errorlevel 1 goto build_failed
if not exist "dist\F5SpeechEdit\F5SpeechEdit.exe" goto build_failed

echo.
echo 正在校正安装脚本编码 ...
"%PY%" tools\fix_iss_encoding.py

rem ---- 有 Inno Setup 就顺便打成安装程序 ----
set "ISCC="
if exist "%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles(x86)%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%ProgramFiles%\Inno Setup 6\ISCC.exe" set "ISCC=%ProgramFiles%\Inno Setup 6\ISCC.exe"
if not defined ISCC if exist "%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe" set "ISCC=%LOCALAPPDATA%\Programs\Inno Setup 6\ISCC.exe"
if not defined ISCC goto no_inno

echo.
echo ============================================================
echo  正在用 Inno Setup 生成安装程序
echo ============================================================
"%ISCC%" installer\f5_speech_edit.iss
if errorlevel 1 goto inno_failed
echo.
echo 完成！安装程序在 dist\installer\ 目录下。
goto done

:no_inno
echo.
echo 未检测到 Inno Setup，只生成了免安装版：dist\F5SpeechEdit\F5SpeechEdit.exe
echo 如需生成安装程序，请先安装 Inno Setup 6：
echo   winget install --id JRSoftware.InnoSetup -e
echo 然后重新运行本脚本，或安装后双击 installer\f5_speech_edit.iss。
goto done

:pip_failed
echo.
echo [错误] 打包工具安装失败，请查看上面的报错。
call :restore_cp
echo.
pause
exit /b 1

:build_failed
echo.
echo [错误] PyInstaller 打包失败，请查看上面的报错。
call :restore_cp
echo.
pause
exit /b 1

:inno_failed
echo.
echo [错误] 生成安装程序失败，请查看上面的报错。
call :restore_cp
echo.
pause
exit /b 1

:done
echo.
echo 提示：安装包只含界面壳；运行环境与模型按需在线安装 / 下载，
echo       模型缓存位于 %%LOCALAPPDATA%%\F5SpeechEdit\models
call :restore_cp
echo.
pause
exit /b 0

:restore_cp
if defined OLDCP chcp %OLDCP% >nul 2>nul
exit /b 0
