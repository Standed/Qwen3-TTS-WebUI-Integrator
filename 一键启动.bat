@echo off
setlocal
chcp 65001 >nul
title Qwen3-TTS 启动器 (By 西羊石AI视频)

echo [Init] Loading...

:: ==============================
::  CRITICAL FIX: 解决网络/代理导致的 502 错误
:: ==============================
set "NO_PROXY=localhost,127.0.0.1,::1"
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "PYTHONUTF8=1"

:: 设置根目录
set "ROOT=%~dp0"
set "PYTHON=%ROOT%walkingwithai\python.exe"

:: 1. 路径检查 (禁止空格)
if not "%ROOT%"=="%ROOT: =%" (
    echo.
    echo [ERROR] Path contains spaces!
    echo [严重错误] 路径中包含空格！
    echo Current Path: %ROOT%
    echo.
    pause
    exit /b
)

:: 2. 检查 Python 环境
if not exist "%PYTHON%" (
    echo.
    echo [ERROR] Python not found.
    echo [错误] 未找到内置 Python 环境。
    echo Missing: %PYTHON%
    echo.
    pause
    exit /b
)

:: 3. 首次运行环境检查与安装
if not exist "%ROOT%.setup_done" (
    echo.
    echo [Info] First time setup...
    echo [信息] 检测到首次运行，正在进行环境检查...
    echo.

    :: (1) 检查并安装 VC++ 运行库
    if exist "%ROOT%VC_redist.x64.exe" (
        echo [Install] Installing VC++ Redistributable...
        echo [安装] 正在安装运行库...
        start /wait "" "%ROOT%VC_redist.x64.exe"
    )

    :: (2) 安装/更新 Python 依赖
    if exist "%ROOT%requirements.txt" (
        echo [Config] Installing dependencies...
        echo [配置] 安装依赖...
        "%PYTHON%" -m pip install -r "%ROOT%requirements.txt"
    )

    :: 标记环境安装完成
    echo > "%ROOT%.setup_done"
    echo.
    echo [Done] Setup complete.
    echo [信息] 环境配置完成！
    timeout /t 3 >nul
)

echo.
echo [Start] Launching Qwen3-TTS...
echo [信息] 正在启动...
echo.

::以此脚本所在目录为基准，进入代码目录
cd /d "%ROOT%optimized_version"

:: 运行程序
"%PYTHON%" app_optimized.py

echo.
echo ==========================================
echo    感谢使用 西羊石AI视频 制作的整合包
echo    联系微信：741375926
echo ==========================================
echo.

pause
