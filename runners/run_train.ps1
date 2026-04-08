# 訓練運行器 - 便捷運行各種訓練腳本
param(
    [Parameter(Position=0)]
    [ValidateSet('demo', 'quick', 'full', 'test')]
    [string]$script = 'demo',
    
    [Parameter()]
    [int]$batches = 1,
    
    [Parameter()]
    [string]$config = 'configs/train.yaml'
)

$pythonPath = 'C:\Users\User\anaconda3\envs\dip\python.exe'

if (-not (Test-Path $pythonPath)) {
    Write-Host "❌ Python 解釋器未找到: $pythonPath" -ForegroundColor Red
    exit 1
}

Write-Host "`n" + ("="*80) -ForegroundColor Cyan
Write-Host "ResNet 物體檢測 訓練運行器" -ForegroundColor Cyan
Write-Host ("="*80) -ForegroundColor Cyan

switch ($script) {
    'demo' {
        Write-Host "`n▶ 運行: 單 Batch 訓練演示 (demo_train.py)" -ForegroundColor Green
        & $pythonPath demo_train.py
    }
    'quick' {
        Write-Host "`n▶ 運行: 快速訓練 ($batches 個 Batch - quick_train.py)" -ForegroundColor Green
        & $pythonPath quick_train.py --batches $batches
    }
    'full' {
        Write-Host "`n▶ 運行: 完整訓練 (train.py)" -ForegroundColor Green
        & $pythonPath train.py --config $config
    }
    'test' {
        Write-Host "`n▶ 運行: 集成測試 (test_training.py)" -ForegroundColor Green
        & $pythonPath test_training.py
    }
}

Write-Host "`n" + ("="*80) -ForegroundColor Cyan
Write-Host "✓ 運行完成" -ForegroundColor Green
Write-Host ("="*80) -ForegroundColor Cyan
Write-Host ""
