# 🚀 快速開始指南

## 最快開始方式

### ✨ 方法 1: 雙擊批處理菜單 (最簡單!)

在項目文件夾中找到並雙擊:
```
train_menu.bat
```

會出現交互式菜單，選擇你要運行的訓練程式。

### 方法 2: 雙擊演示腳本

在項目文件夾中找到並雙擊:
```
run_demo.bat
```

直接運行單個 Batch 的完整訓練演示。

### 方法 3: PowerShell 命令

```powershell
# 進入項目目錄
cd c:\Users\User\Downloads\detector_project

# 運行演示
.\run_train.ps1 -script demo

# 快速訓練 3 個 Batch
.\run_train.ps1 -script quick -batches 3
```

### 方法 4: 完整 Python 路徑

```powershell
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py
```

---

## 🎯 訓練程式說明

| 程式 | 文件 | 時間 | 用途 |
|------|------|------|------|
| **演示** | `demo_train.py` | 5-10 秒 | 驗證訓練流程 ✅ |
| **快速** | `quick_train.py` | 可變 | 快速測試多個 Batch |
| **完整** | `train.py` | 數小時 | 完整訓練 |
| **測試** | `test_training.py` | 20-30 秒 | 測試所有組件 |

---

## 📊 預期輸出

運行演示腳本後會看到:

```
================================================================================
ResNet 物體檢測 - 單 Batch 訓練演示
================================================================================

[1] 建立模型架構...
✓ 模型建立成功
  - 主幹網路 (Backbone): ResNet-50
  - 頸部網路 (Neck): SPPF
  - 檢測頭 (Head): DecoupledHead
  - 訓練設備: cpu
  - 模型參數數: 29,017,664

[2] 從訓練集提取 1 個 Batch...
✓ 成功加載 Batch:
  - 圖片數量: 32
  - 圖片尺寸: torch.Size([416, 416]) (HxW)
  - 圖片格式: RGB 歸一化 (均值/標準差)
  - 圖片數據範圍: [-2.118, 2.640]

[3] 執行前向傳播...
✓ 前向傳播成功:
  - 輸出類型: <class 'tuple'>
  - 分類 logits 形狀: torch.Size([32, 256, 13, 13])
  - 迴歸特徵形狀: torch.Size([32, 256, 13, 13])

[4] 計算損失函數...
✓ 損失計算成功: 1.021105

[5] 執行反向傳播...
✓ 反向傳播成功
  - 梯度 L2 範數: 33.278136

[6] 執行優化器步進...
✓ 優化器步進成功
  - 學習率: 0.010000
  - 動量: 0.937000
  - 權重衰減: 0.000500

================================================================================
✓ 訓練演示完成！
================================================================================

訓練流程驗證結果：
  ✓ 數據加載: 成功
  ✓ 前向傳播: 成功
  ✓ 損失計算: 成功
  ✓ 反向傳播: 成功
  ✓ 優化器步進: 成功

系統已準備好進行完整訓練！
```

---

## 🏗️ 模型架構

```
輸入圖片 (416×416×3)
        ↓
┌─────────────────────┐
│   ResNet-50         │ 25.5M 參數
│   (Backbone)        │ 輸出: 2048 通道
└─────────────────────┘
        ↓
┌─────────────────────┐
│   SPPF Neck         │ 空間金字塔池化
│                     │ 輸出: 256 通道, 13×13
└─────────────────────┘
        ↓
┌─────────────────────┐
│ DecoupledHead       │ 分類 + 迴歸
│ ├─ 分類分支        │ 
│ └─ 迴歸分支        │
└─────────────────────┘
        ↓
    輸出: (cls_logits, reg_features)
```

---

## 🔧 配置

### 訓練超參數 (`configs/train.yaml`)

```yaml
# 訓練配置
num_epochs: 100          # 訓練 Epoch 數
batch_size: 32           # 批次大小
learning_rate: 0.01      # 學習率
momentum: 0.937          # 動量
weight_decay: 5e-4       # 權重衰減
warmup_epochs: 5         # 預熱 Epoch 數

# 學習率排程
scheduler: warmup_cosine
min_lr: 1e-6

# 模型
backbone: resnet50
neck: sppf
head: decoupled
head_out_dim: 256

# 數據集
train_samples: 1000
val_samples: 200
image_size: 416
```

---

## ✅ 訓練流程

```
1️⃣  數據加載 (32 張 416×416 RGB 圖片)
        ↓
2️⃣  前向傳播 (ResNet-50 → SPPF → DecoupledHead)
        ↓
3️⃣  損失計算 (BCELoss + GIoULoss)
        ↓
4️⃣  反向傳播 (計算梯度)
        ↓
5️⃣  優化器步進 (SGD 更新參數)
        ↓
6️⃣  學習率調整 (Warmup + Cosine Annealing)
```

---

## 📋 文件列表

### 訓練腳本
- ✅ `demo_train.py` - 單 Batch 演示 (推薦首先運行!)
- ✅ `quick_train.py` - 快速訓練多個 Batch
- ✅ `train.py` - 完整訓練程式
- ✅ `validate.py` - 驗證/評估脚本

### 幫助腳本
- 🎯 `train_menu.bat` - 交互式菜單 (推薦!)
- 🎯 `run_demo.bat` - 直接運行演示
- 🎯 `run_train.ps1` - PowerShell 運行器

### 配置
- 📝 `configs/train.yaml` - 訓練配置

### 文檔
- 📖 `TRAINING_GUIDE.md` - 完整訓練指南
- 📖 `QUICK_START.md` - 快速開始 (當前文件)

### 測試
- 🧪 `test_training.py` - 集成測試 (6 個測試, 全通過 ✅)

---

## 🚀 推薦的使用流程

### 第 1 步: 驗證系統
```
雙擊 run_demo.bat
或
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py
```
✅ 應該看到完整的訓練流程和所有 ✓ 標記

### 第 2 步: 運行測試 (可選)
```
C:\Users\User\anaconda3\envs\dip\python.exe test_training.py
```
✅ 應該看到 6 個測試全部通過

### 第 3 步: 快速測試訓練
```
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3
```
✅ 應該看到 3 個 Batch 的訓練進度

### 第 4 步: 完整訓練
```
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml
```

---

## 🎓 模型性能

### 預期指標
- 模型大小: ~110 MB
- 推理速度 (CPU): ~1-2 秒/圖片
- 推理速度 (GPU): ~50-100 ms/圖片 (如果可用)
- 訓練時間 (CPU, 100 Epoch): ~10-20 小時
- 訓練時間 (GPU, 100 Epoch): ~1-2 小時 (如果可用)

### 損失函數組成
```python
Total Loss = α·分類損失 + β·置信度損失 + γ·邊界框損失
           = 1.0·BCE + 1.0·BCE + 2.0·GIoU
```

---

## ⚙️ 進階配置

### 使用 GPU (如果可用)

模型會自動偵測 CUDA:
```python
# 在訓練中自動使用:
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

### 調整學習率

編輯 `configs/train.yaml`:
```yaml
learning_rate: 0.001    # 改小學習率
warmup_epochs: 10       # 增加預熱 Epoch
```

### 改變批次大小

編輯 `configs/train.yaml`:
```yaml
batch_size: 16          # 改小以節省內存
```

---

## 🐛 故障排除

### 問題: "Python was not found"
**解決方案**: 
- 使用完整路徑: `C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py`
- 或 使用提供的 `.bat` 批處理腳本

### 問題: 訓練速度很慢
**原因**: 使用 CPU 訓練
**解決方案**: 
- 如果有 GPU，安裝 CUDA 和 cuDNN
- 減少訓練 Epoch 數進行測試

### 問題: 內存不足
**解決方案**:
- 減少 `batch_size` (例如 32 → 16)
- 減少 `train_samples`

---

## 📚 詳細指南

更多詳細信息請查看: `TRAINING_GUIDE.md`

---

## ✨ 快速命令參考

```powershell
# 演示訓練 (5-10 秒)
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py

# 快速訓練 3 個 Batch (~30 秒)
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3

# 快速訓練 5 個 Batch (~50 秒)
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 5

# 運行測試 (20 秒)
C:\Users\User\anaconda3\envs\dip\python.exe test_training.py

# 完整訓練
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml

# 恢復訓練
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml --resume outputs/checkpoint_epoch_050.pt
```

---

## 🎉 開始訓練!

👉 **現在就雙擊 `train_menu.bat` 或 `run_demo.bat` 開始吧!**

祝訓練順利! 🚀
