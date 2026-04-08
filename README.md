# 🚀 ResNet 物體檢測系統

完整的 ResNet-50 + SPPF + DecoupledHead 物體檢測實現

## ⚡ 快速開始

### 方式 1: 直接双击 (最簡單!) ⭐

在 `runners/` 文件夾中双击:
- `train_menu.bat` - 交互式菜單 (推薦!)
- `run_demo.bat` - 直接運行演示

### 方式 2: PowerShell

```powershell
cd c:\Users\User\Downloads\detector_project

# 運行演示 (5-10 秒)
C:\Users\User\anaconda3\envs\dip\python.exe scripts/demo_train.py

# 快速訓練 (3 個 Batch)
C:\Users\User\anaconda3\envs\dip\python.exe scripts/quick_train.py --batches 3

# 運行測試 (6 個測試全通過 ✅)
C:\Users\User\anaconda3\envs\dip\python.exe tests/test_training.py
```

## 📚 主要文檔

| 文件 | 說明 |
|------|------|
| **[QUICK_START.md](docs/QUICK_START.md)** | ⭐ 快速開始指南 (首先閱讀!) |
| **[DIRECTORY_STRUCTURE.md](DIRECTORY_STRUCTURE.md)** | 項目文件夾結構說明 |
| **[TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md)** | 完整訓練指南 |

## 🏗️ 項目結構

```
detector_project/
├── scripts/              ← 訓練腳本 (demo_train.py, train.py 等)
├── runners/              ← 便捷運行 (train_menu.bat, run_demo.bat)
├── tests/                ← 測試套件 (6 個測試全通過 ✅)
├── models/               ← 神經網路 (ResNet-50, SPPF, DecoupledHead)
├── data/                 ← 數據模塊 (VOC, COCO, Dummy)
├── utils/                ← 工具模塊 (Scheduler, Metrics, NMS)
├── configs/              ← 配置文件 (train.yaml)
├── docs/                 ← 文檔
├── outputs/              ← 訓練輸出 (自動創建)
└── README.md             ← 本文件
```

詳細見: [DIRECTORY_STRUCTURE.md](DIRECTORY_STRUCTURE.md)

## 🎯 模型架構

- **Backbone**: ResNet-50 (25.5M 參數)
- **Neck**: SPPF (空間金字塔池化)
- **Head**: DecoupledHead (分類+迴歸解耦)
- **總參數**: 29,017,664

## ✅ 系統驗證

```
✓ 集成測試: 6 個測試全通過 ✅
✓ 單 Batch 訓練: 驗證成功
✓ 前向傳播: 成功
✓ 反向傳播: 成功
✓ 優化器步進: 成功
```

## 📈 訓練環境

- Python: 3.8+
- PyTorch: 2.8.0+
- CUDA: 可選

## 🚀 推薦使用流程

**第 1 步**: 运行演示 (5-10 秒)
```
雙按 runners/run_demo.bat
或
python scripts/demo_train.py
```

**第 2 步**: 快速訓練 (30-50 秒)
```
python scripts/quick_train.py --batches 3
```

**第 3 步**: 完整訓練
```
python scripts/train.py --config configs/train.yaml
```

## 📖 閱讀順序

1. 本文件 (README.md) ← 你在這裡
2. [DIRECTORY_STRUCTURE.md](DIRECTORY_STRUCTURE.md) - 項目結構
3. [docs/QUICK_START.md](docs/QUICK_START.md) - 快速開始
4. [docs/TRAINING_GUIDE.md](docs/TRAINING_GUIDE.md) - 詳細指南

## 🐛 故障排除

| 問題 | 解決方案 |
|------|--------|
| Python 未找到 | 使用完整路徑: `C:\Users\User\anaconda3\envs\dip\python.exe` |
| 訓練緩慢 | 安裝 CUDA/cuDNN 使用 GPU |
| 內存不足 | 減少 batch_size |

## 📝 許可證

MIT License - 見 [LICENSE](LICENSE)

---

🎉 **現在就開始吧!**

👉 双击 `runners/train_menu.bat` 或 `runners/run_demo.bat`
