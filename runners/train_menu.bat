@echo off
chcp 65001 >nul
setlocal enabledelayedexpansion

REM ============================================================
REM ResNet 物體檢測 - 快速訓練菜單
REM ============================================================

:menu
echo.
echo ============================================================
echo ResNet 物體檢測 - 訓練菜單
echo ============================================================
echo.
echo 選擇要運行的訓練程式:
echo.
echo [1] 單 Batch 訓練演示 (demo_train.py) - 推薦!
echo [2] 快速訓練 3 個 Batch (quick_train.py)
echo [3] 快速訓練 5 個 Batch
echo [4] 運行集成測試 (test_training.py)
echo [5] 完整訓練 (train.py)
echo [0] 退出
echo.

set /p choice="請輸入選擇 (0-5): "

if "%choice%"=="1" goto demo
if "%choice%"=="2" goto quick3
if "%choice%"=="3" goto quick5
if "%choice%"=="4" goto test
if "%choice%"=="5" goto full
if "%choice%"=="0" goto end

echo 無效選擇，請重試。
timeout /t 2 >nul
goto menu

:demo
echo.
echo ============================================================
echo 運行: 單 Batch 訓練演示
echo ============================================================
echo.
cd /d "%~dp0"
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py
pause
goto menu

:quick3
echo.
echo ============================================================
echo 運行: 快速訓練 3 個 Batch
echo ============================================================
echo.
cd /d "%~dp0"
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3
pause
goto menu

:quick5
echo.
echo ============================================================
echo 運行: 快速訓練 5 個 Batch
echo ============================================================
echo.
cd /d "%~dp0"
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 5
pause
goto menu

:test
echo.
echo ============================================================
echo 運行: 集成測試
echo ============================================================
echo.
cd /d "%~dp0"
C:\Users\User\anaconda3\envs\dip\python.exe test_training.py
pause
goto menu

:full
echo.
echo ============================================================
echo 運行: 完整訓練
echo ============================================================
echo.
cd /d "%~dp0"
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml
pause
goto menu

:end
echo.
echo 再見！
echo.
