@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM 訓練演示 - 單個 Batch 訓練
echo.
echo ================================================================================
echo ResNet 物體檢測 - 單 Batch 訓練演示
echo ================================================================================
echo.

cd /d "%~dp0"

C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py

pause
