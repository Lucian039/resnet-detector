# ResNet 物體檢測 訓練指南

## 快速開始

### 方式 1: 使用批處理腳本 (推薦給 Windows 用戶)

直接雙擊或在 PowerShell 中運行：

```powershell
# 單個 Batch 訓練演示
.\run_demo.bat

# 或使用 PowerShell 運行
.\run_train.ps1 -script demo
```

### 方式 2: 使用 PowerShell 腳本

```powershell
# 單個 Batch 訓練演示
.\run_train.ps1 -script demo

# 快速訓練 3 個 Batch
.\run_train.ps1 -script quick -batches 3

# 完整訓練
.\run_train.ps1 -script full

# 運行集成測試
.\run_train.ps1 -script test
```

### 方式 3: 使用完整 Python 路徑

```powershell
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml
```

## 各訓練腳本說明

### 1️⃣ `demo_train.py` - 單個 Batch 訓練演示

**用途**: 驗證整個訓練流程是否正常工作

**特點**:
- 加載 1 個 Batch (32 張圖片)
- 顯示詳細的訓練步驟信息
- 包含梯度統計信息
- 適合快速驗證和調試

**運行時間**: ~5-10 秒

**輸出範例**:
```
[1] 建立模型架構...
✓ 模型建立成功
  - 主幹網路 (Backbone): ResNet-50
  - 頸部網路 (Neck): SPPF
  - 檢測頭 (Head): DecoupledHead

[2] 從訓練集提取 1 個 Batch...
✓ 成功加載 Batch:
  - 圖片數量: 32
  - 圖片尺寸: torch.Size([416, 416]) (HxW)

[3] 執行前向傳播...
✓ 前向傳播成功:
  - 分類 logits 形狀: torch.Size([32, 256, 13, 13])
  - 迴歸特徵形狀: torch.Size([32, 256, 13, 13])

[4] 計算損失函數...
✓ 損失計算成功: 1.040217

[5] 執行反向傳播...
✓ 反向傳播成功
  - 梯度 L2 範數: 33.316694

[6] 執行優化器步進...
✓ 優化器步進成功
  - 學習率: 0.010000
  - 動量: 0.937000
  - 權重衰減: 0.000500
```

### 2️⃣ `quick_train.py` - 快速訓練多個 Batch

**用途**: 快速測試訓練循環是否正常

**用法**:
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe quick_train.py --batches 3
```

**參數**:
- `--batches N`: 訓練的 Batch 數量 (默認: 1)
- `--config FILE`: 配置文件路徑 (默認: configs/train.yaml)

**輸出信息**:
- 每個 Batch 的圖片信息
- 前向傳播輸出尺寸
- 損失值
- 梯度統計
- 學習率進度

**運行時間**: 每個 Batch ~5-10 秒

### 3️⃣ `train.py` - 完整訓練程式

**用途**: 進行完整的多 Epoch 訓練

**用法**:
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe train.py --config configs/train.yaml
```

**參數**:
- `--config FILE`: 配置文件路徑 (默認: configs/train.yaml)
- `--resume CHECKPOINT`: 從檢查點恢復訓練
- `--eval`: 只進行評估，不訓練

**功能**:
- 多 Epoch 訓練
- 定期檢查點保存
- 驗證集評估
- 損失曲線記錄
- 學習曲線可視化

### 4️⃣ `test_training.py` - 集成測試

**用途**: 驗證整個訓練系統的所有組件

**用法**:
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe test_training.py
```

**測試項目** (6 個):
1. ✅ 學習率排程器 (Warmup, Cosine, MultiStep 等)
2. ✅ 評估指標 (mAP, 準確度, Timer)
3. ✅ 訓練器創建
4. ✅ 單個 Epoch 訓練
5. ✅ 檢查點保存/加載
6. ✅ 學習曲線生成

**運行時間**: ~20-30 秒

## 模型配置

**配置文件**: `configs/train.yaml`

### 訓練超參數
```yaml
num_epochs: 100          # 訓練 Epoch 數
batch_size: 32           # 批次大小
learning_rate: 0.01      # 學習率
momentum: 0.937          # 動量
weight_decay: 5e-4       # 權重衰減
warmup_epochs: 5         # 預熱 Epoch 數
min_lr: 1e-6             # 最小學習率
```

### 模型架構
```yaml
backbone: resnet50       # 主幹網路
neck: sppf              # 頸部網路
head: decoupled         # 檢測頭
```

### 數據集
```yaml
train_samples: 1000     # 訓練樣本數
val_samples: 200        # 驗證樣本數
image_size: 416         # 圖片尺寸
batch_size: 32          # 批次大小
```

## 模型架構說明

### Backbone (主幹網路): ResNet-50
- **功能**: 提取圖片特徵
- **輸出**: 形狀 [B, 2048, 13, 13]
- **參數數**: ~25.5M

### Neck (頸部網路): SPPF
- **功能**: 多尺度特徵融合
- **輸出**: 形狀 [B, 256, 13, 13]
- **功能**: 使用空間金字塔池化

### Head (檢測頭): DecoupledHead
- **功能**: 分類和邊界框迴歸
- **分類分支**: 2 層卷積層
- **迴歸分支**: 2 層卷積層
- **輸出**: (分類 logits, 迴歸特徵)

## 訓練流程

```
1. 數據加載
   ↓
2. 模型初始化 (ResNet-50 + SPPF + DecoupledHead)
   ↓
3. 前向傳播 (Backbone → Neck → Head)
   ↓
4. 損失計算 (BCELoss + GIoULoss + FocalLoss)
   ↓
5. 反向傳播 (計算梯度)
   ↓
6. 優化器步進 (SGD 更新參數)
   ↓
7. 學習率排程調整
   ↓
8. 重複步驟 1-7
```

## 損失函數

組合損失 = α·分類損失 + β·置信度損失 + γ·邊界框損失

- **分類損失**: Binary Cross Entropy (BCE)
- **置信度損失**: Binary Cross Entropy (BCE)  
- **邊界框損失**: Generalized IoU (GIoU)

權重配置:
```python
cls_loss_weight = 1.0
conf_loss_weight = 1.0
reg_loss_weight = 2.0
```

## 學習率排程

支持多種排程策略:

### 1. Warmup + Cosine Annealing (推薦)
```yaml
scheduler: warmup_cosine
warmup_epochs: 5
```
- 前 5 個 Epoch: 線性增加 (0 → 0.01)
- 之後: 餘弦衰減 (0.01 → 1e-6)

### 2. Warmup + MultiStep
```yaml
scheduler: warmup_multistep
warmup_epochs: 5
milestone_epochs: [30, 60, 90]
gamma: 0.1
```

### 3. Exponential Decay
```yaml
scheduler: exponential
gamma: 0.95
```

## 評估指標

### mAP (Mean Average Precision)
- 計算所有類別的平均精度
- 使用 11-point 插值法
- IoU 閾值: 0.5

### 其他指標
- 精度 (Precision)
- 召回率 (Recall)
- F1 分數
- 混淆矩陣

## 檢查點管理

### 自動保存
```yaml
save_interval: 5  # 每 5 個 Epoch 保存一次
output_dir: ./outputs
```

### 恢復訓練
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe train.py \
  --config configs/train.yaml \
  --resume outputs/checkpoint_epoch_050.pt
```

## 輸出文件

訓練完成後生成:

```
outputs/
├── checkpoint_epoch_001.pt    # 檢查點
├── checkpoint_epoch_005.pt
├── ...
├── learning_curves.png        # 學習曲線圖
├── history.json              # 訓練歷史
└── final_model.pt            # 最終模型
```

## 故障排除

### 問題: Python 命令未找到
**解決方案**: 使用完整路徑
```powershell
C:\Users\User\anaconda3\envs\dip\python.exe demo_train.py
```

### 問題: 內存不足
**解決方案**: 減少 batch_size
```yaml
batch_size: 16  # 改小
```

### 問題: 訓練速度慢
**建議**:
- 使用 GPU 設備 (如果可用)
- 減少 warmup_epochs
- 增加 batch_size

## 常見命令

```powershell
# 1. 快速驗證訓練流程 (推薦首先運行)
.\run_train.ps1 -script demo

# 2. 快速測試 3 個 Batch
.\run_train.ps1 -script quick -batches 3

# 3. 運行集成測試
.\run_train.ps1 -script test

# 4. 開始完整訓練
.\run_train.ps1 -script full

# 5. 恢復訓練
C:\Users\User\anaconda3\envs\dip\python.exe train.py \
  --config configs/train.yaml \
  --resume outputs/checkpoint_epoch_050.pt
```

## 下一步

1. ✅ 運行 `demo_train.py` 驗證訓練流程
2. ✅ 查看 `test_training.py` 的測試結果
3. 📊 準備真實數據集 (VOC 或 COCO)
4. 🎯 開始完整訓練

祝訓練順利! 🚀
