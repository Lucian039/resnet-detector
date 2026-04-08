# 📁 ResNet 物體檢測 - 項目結構指南

## 🎯 整體架構

```
detector_project/
│
├── 📂 scripts/                    👈 訓練和驗證腳本
│   ├── demo_train.py             ⭐ 單 Batch 訓練演示 (推薦首先運行!)
│   ├── quick_train.py            快速訓練多個 Batch
│   ├── train.py                  完整訓練程式
│   ├── trainer.py                訓練器核心類
│   └── validate.py               模型驗證/評估腳本
│
├── 📂 runners/                    👈 便捷運行腳本 (直接雙擊!)
│   ├── train_menu.bat            ⭐ 交互式菜單 (推薦!)
│   ├── run_demo.bat              直接運行演示
│   └── run_train.ps1             PowerShell 運行器
│
├── 📂 tests/                      👈 測試套件
│   ├── test_training.py          ⭐ 集成測試 (6 個測試, 全通過 ✅)
│   ├── test_dataloader.py        數據加載器測試
│   ├── test_loss.py              損失函數測試
│   ├── test_postprocessing.py    後處理測試
│   └── test.py                   其他測試
│
├── 📂 models/                     👈 神經網路模塊
│   ├── backbone/                 Backbone (ResNet-50)
│   ├── neck/                     Neck (SPPF)
│   ├── head/                     Head (DecoupledHead)
│   └── loss/                     損失函數
│
├── 📂 data/                       👈 數據加載模塊
│   ├── datasets.py               VOC/COCO/Dummy 數據集
│   ├── dataloader.py             DataLoader 工廠函數
│   └── augmentations.py          數據增強 + Mosaic + MixUp
│
├── 📂 utils/                      👈 工具模塊
│   ├── scheduler.py              6 種學習率排程
│   ├── metrics.py                mAP 和評估指標
│   ├── postprocessing.py         NMS 後處理
│   └── basic.py                  基本模塊
│
├── 📂 configs/                    👈 訓練配置
│   └── train.yaml                訓練超參數配置
│
├── 📂 docs/                       👈 文檔
│   ├── QUICK_START.md            ⭐ 快速開始指南 (必讀!)
│   ├── TRAINING_GUIDE.md         完整訓練指南
│   ├── LOSS_MODULE_SUMMARY.md    損失函數模塊說明
│   └── PROJECT_SUMMARY.py        項目詳細總結
│
├── 📂 outputs/                    👈 訓練輸出 (自動創建)
│   ├── checkpoint_epoch_XXX.pt   檢查點
│   ├── learning_curves.png       學習曲線圖
│   └── history.json              訓練歷史
│
├── 📂 __pycache__/               (Python 緩存，可忽略)
│
├── .git/                         (Git 版本控制)
├── .gitignore                    Git 忽略文件
├── requirements.txt              依賴包列表
├── README.md                     本文件
└── LICENSE                       許可證
```

---

## 🚀 快速開始 (3 種方法)

### ✨ 方法 1: 直接雙擊 (最簡單!) ⭐

1. **打開 `runners/` 文件夾**
2. **雙擊 `train_menu.bat`** 或 `run_demo.bat`
3. **根據提示選擇訓練程式**

**預期結果**: 自動運行訓練演示，5-10 秒內看到完整的訓練流程

```
[1] 建立模型架構...
✓ 模型建立成功
  - Backbone: ResNet-50
  - Neck: SPPF
  - Head: DecoupledHead

[2] 從訓練集提取 1 個 Batch...
✓ 成功加載 Batch (32 張圖片, 416×416)

[3] 執行前向傳播...
✓ 前向傳播成功
  - 分類 logits: torch.Size([32, 256, 13, 13])
  - 迴歸特徵: torch.Size([32, 256, 13, 13])

[4] 計算損失函數...
✓ 損失計算成功 (Loss ~ 1.02)

[5] 執行反向傳播...
✓ 反向傳播成功 (梯度 ~ 33)

[6] 執行優化器步進...
✓ 優化器步進成功 (LR = 0.01)

✓ 訓練流程驗證成功！
```

### 方法 2: 使用 PowerShell

```powershell
cd c:\Users\User\Downloads\detector_project

# 運行演示
.\runners\run_train.ps1 -script demo

# 快速訓練 3 個 Batch
.\runners\run_train.ps1 -script quick -batches 3

# 運行集成測試
.\runners\run_train.ps1 -script test

# 完整訓練
.\runners\run_train.ps1 -script full
```

### 方法 3: 直接運行 Python

```powershell
cd c:\Users\User\Downloads\detector_project

# 使用完整 Python 路徑
C:\Users\User\anaconda3\envs\dip\python.exe scripts/demo_train.py
C:\Users\User\anaconda3\envs\dip\python.exe scripts/quick_train.py --batches 3
C:\Users\User\anaconda3\envs\dip\python.exe tests/test_training.py
```

---

## 📚 文檔指南

### 📖 必讀文檔

| 文件 | 位置 | 用途 |
|------|------|------|
| **QUICK_START.md** | `docs/` | ⭐ 快速開始 (首先閱讀!) |
| **TRAINING_GUIDE.md** | `docs/` | 完整訓練指南 |
| **README.md** | 項目根目錄 | 本文件 (項目結構) |

### 📖 參考文檔

| 文件 | 位置 | 用途 |
|------|------|------|
| LOSS_MODULE_SUMMARY.md | `docs/` | 損失函數模塊說明 |
| PROJECT_SUMMARY.py | `docs/` | 運行看完整項目摘要 |

### 查看完整項目摘要

```powershell
C:\Users\User\anaconda3\envs\dip\python.exe docs/PROJECT_SUMMARY.py
```

---

## 🎯 各文件夾說明

### 📂 `scripts/` - 訓練和驗證腳本

```
scripts/
├── demo_train.py          ⭐ 單 Batch 訓練演示 (5-10 秒)
├── quick_train.py         快速訓練多個 Batch
├── train.py               完整訓練程式 (100 Epoch)
├── trainer.py             訓練器核心類 (Trainer)
└── validate.py            模型驗證腳本
```

**使用**:
```powershell
# 演示訓練
cd scripts
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py

# 快速訓練 3 個 Batch
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3

# 完整訓練
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config ../configs/train.yaml
```

### 📂 `runners/` - 便捷運行腳本

```
runners/
├── train_menu.bat       ⭐ 交互式菜單 (直接雙擊!)
├── run_demo.bat         直接運行演示
└── run_train.ps1        PowerShell 運行器
```

**使用**:
```powershell
# 方式 1: 直接雙擊 BAT 文件
# 方式 2: PowerShell 運行
.\run_train.ps1 -script demo
```

### 📂 `tests/` - 測試套件

```
tests/
├── test_training.py          ⭐ 集成測試 (6 個測試, 全通過 ✅)
├── test_dataloader.py        數據加載器測試
├── test_loss.py              損失函數測試
├── test_postprocessing.py    後處理 (NMS) 測試
└── test.py                   其他測試
```

**運行所有測試**:
```powershell
cd tests
C:\Users\User\anaconda3\envs\dip\python.exe test_training.py
```

### 📂 `models/` - 神經網路模塊

```
models/
├── backbone/                ResNet-50 主幹網路 (25.5M 參數)
│   └── resnet.py
│
├── neck/                    SPPF 頸部網路
│   └── sppf.py
│
├── head/                    DecoupledHead 檢測頭
│   └── decoupled_head.py
│
└── loss/                    損失函數模塊
    ├── losses.py            BCE, GIoU, Focal Loss
    ├── assigner.py          目標分配 (OTA)
    └── __init__.py
```

### 📂 `data/` - 數據加載模塊

```
data/
├── datasets.py             VOC, COCO, Dummy 數據集 (1000 默認訓練樣本)
├── dataloader.py           DataLoader 工廠函數
└── augmentations.py        13+ 數據增強 + Mosaic + MixUp
```

### 📂 `utils/` - 工具模塊

```
utils/
├── scheduler.py            6 種學習率排程 (Warmup, Cosine, MultiStep 等)
├── metrics.py              mAP 計算 + 評估指標
├── postprocessing.py       NMS + SoftNMS 後處理
└── basic.py                基本模塊 (Conv2d, etc)
```

### 📂 `configs/` - 配置文件

```
configs/
└── train.yaml              訓練超參數配置
    ├── 訓練參數 (num_epochs, batch_size, lr, etc)
    ├── 模型架構 (backbone, neck, head)
    ├── 學習率排程 (warmup_cosine)
    └── 數據集 (train_samples, val_samples)
```

### 📂 `docs/` - 文檔

```
docs/
├── QUICK_START.md          快速開始指南 (必讀!)
├── TRAINING_GUIDE.md       完整訓練指南
├── LOSS_MODULE_SUMMARY.md  損失函數說明
└── PROJECT_SUMMARY.py      項目摘要
```

### 📂 `outputs/` - 訓練輸出

```
outputs/                 (訓練時自動創建)
├── checkpoint_epoch_*.pt   模型檢查點
├── learning_curves.png     學習曲線圖表
└── history.json           訓練歷史
```

---

## 📊 推薦使用流程

### 第 1 步: 快速驗證 (5-10 秒) ⭐
```powershell
# 方式 1: 直接雙擊
runners/run_demo.bat

# 方式 2: 使用菜單
runners/train_menu.bat  → 選擇 [1]

# 方式 3: Commands
C:\Users\User\anaconda3\envs\dip\python.exe scripts/demo_train.py
```

**預期**: 看到所有 ✓ 標記，訓練流程驗證成功

### 第 2 步: 運行測試 (可選, 20 秒)
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe tests/test_training.py
```

**預期**: 6 個測試全部通過 ✅

### 第 3 步: 快速訓練 (30-50 秒)
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe scripts/quick_train.py --batches 3
```

**預期**: 3 個 Batch 的完整訓練

### 第 4 步: 完整訓練
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe scripts/train.py --config configs/train.yaml
```

**預期**: 100 Epoch 訓練完成

---

## 🏗️ 模型架構

```
輸入圖片 (416×416×3)
        ↓
┌─────────────────────────────┐
│  Backbone: ResNet-50        │ 25.5M 參數
│  輸出: [B, 2048, 13, 13]   │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│  Neck: SPPF                 │ 空間金字塔池化
│  輸出: [B, 256, 13, 13]     │
└─────────────────────────────┘
        ↓
┌─────────────────────────────┐
│  Head: DecoupledHead        │ 分類 + 迴歸
│  ├─ 分類分支               │
│  └─ 迴歸分支               │
│  輸出: 2 個特徵圖          │
└─────────────────────────────┘
        ↓
    損失函數計算
        ↓
    反向傳播更新
```

---

## ✅ 系統檢查表

在開始訓練前，確認以下事項:

- [ ] Python 環境: `C:\Users\User\anaconda3\envs\dip\`
- [ ] PyTorch 已安裝: `2.8.0+`
- [ ] 項目文件夾結構整理完成
- [ ] 配置文件: `configs/train.yaml`
- [ ] 運行演示成功: `scripts/demo_train.py` ✅
- [ ] 集成測試通過: `tests/test_training.py` ✅

---

## 🐛 常見問題

### Q: Python 命令未找到
**A**: 使用完整路徑 `C:\Users\User\anaconda3\envs\dip\python.exe`

### Q: 培訓檔案的舊位置在哪裡?
**A**: 文件已組織到新結構:
- 訓練腳本 → `scripts/`
- 測試文件 → `tests/`
- 批處理文件 → `runners/`
- 文檔 → `docs/`

### Q: 如何恢復舊結構?
**A**: 文件已備份在 Git，可以查看歷史記錄

### Q: 訓練速度很慢
**A**: 看看是否使用 CPU。建議:
- 安裝 CUDA/cuDNN 使用 GPU
- 或減少 `batch_size` / `train_samples`

---

## 📈 下一步

1. ✅ 閱讀 `docs/QUICK_START.md`
2. ✅ 運行演示: `scripts/demo_train.py`
3. ✅ 運行測試: `tests/test_training.py`
4. 📊 準備真實數據集 (VOC 或 COCO)
5. 🚀 開始完整訓練

---

## 📞 支援

- 快速問題: 查看 `docs/QUICK_START.md`
- 訓練配置: 編輯 `configs/train.yaml`
- 高級用法: 查看 `docs/TRAINING_GUIDE.md`

---

## 📝 許可證

見 `LICENSE` 文件

---

**祝訓練順利！** 🚀

*最後更新: 2026年4月8日*
