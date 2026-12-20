@echo off
setlocal EnableExtensions

rem ===========================================================================
rem  DO NOT RESAVE THIS FILE IN ANOTHER ENCODING (see the header of setup.bat).
rem  Keep it as ANSI / GBK (cp936) with CRLF line endings, and keep every real
rem  command ASCII-only: cmd.exe decodes batch lines with the console code page
rem  (936 on Chinese Windows), so a UTF-8 copy produces mojibake errors such as
rem  "'涘缓铏氭嫙鐜' is not recognized as an internal or external command".
rem ===========================================================================

set "OLDCP="
for /f "tokens=2 delims=:" %%a in ('chcp') do set "OLDCP=%%a"
set "OLDCP=%OLDCP: =%"
set "OLDCP=%OLDCP:.=%"
chcp 936 >nul 2>nul

cd /d "%~dp0"
title F5-TTS 语音编辑

set "PY=venv\Scripts\python.exe"

if not exist "%PY%" (
  echo 未找到虚拟环境，请先双击 setup.bat 完成安装。
  call :restore_cp
  echo.
  pause
  exit /b 1
)

"%PY%" main.py
set "RC=%ERRORLEVEL%"
call :restore_cp
if not "%RC%"=="0" pause
exit /b %RC%

:restore_cp
if defined OLDCP chcp %OLDCP% >nul 2>nul
exit /b 0
