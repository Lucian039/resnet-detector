# 損失函數與目標分配模塊文檔

## 目錄

- [概述](#概述)
- [損失函數](#損失函數)
  - [BCE Loss](#bce-loss)
  - [GIoU Loss](#giou-loss)
  - [Focal Loss](#focal-loss)
  - [組合損失](#組合損失)
- [目標分配](#目標分配)
  - [任務對齐分配器](#任務對齐分配器)
  - [簡單分配器](#簡單分配器)
- [使用示例](#使用示例)
- [數學原理](#數學原理)

---

## 概述

目標檢測的損失函數設計包括三個主要部分：

1. **分類損失** - 預測物體的類別
2. **置信度損失** - 預測是否包含物體
3. **迴歸損失** - 預測邊界框位置
4. **目標分配** - 決定哪個預測對應哪個真實標籤（最關鍵）

```
目標檢測損失函數框架
├── 分類損失 (Classification Loss)
│   ├── BCE Loss (簡單)
│   └── Focal Loss (處理類別不平衡)
├── 置信度損失 (Confidence Loss)
│   └── BCE Loss
├── 迴歸損失 (Regression Loss)
│   └── GIoU Loss (更好的邊界框度量)
└── 目標分配 (Label Assignment) ⭐ 最關鍵
    ├── 任務對齐分配 (OTA - 推薦)
    └── 簡單 IoU 分配 (快速)
```

---

## 損失函數

### BCE Loss

**二元交叉熵損失** - 用於分類和置信度預測

#### 數學公式

$$BCE = -[y \log(\sigma(x)) + (1-y) \log(1-\sigma(x))]$$

其中：
- $x$ 是模型輸出的 logit
- $y$ 是目標標籤 (0 或 1)
- $\sigma(x)$ 是 sigmoid 函數

#### 特點
- ✓ 簡單直觀
- ✓ 數值穩定
- ✓ 計算高效
- ✗ 對類別不平衡敏感

#### 使用示例

```python
from models.loss import BCELoss
import torch

bce_loss = BCELoss(reduction='mean')

# 預測（logits）
pred = torch.randn(batch_size, num_anchors, num_classes)

# 目標標籤
target = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()

loss = bce_loss(pred, target)
```

---

### GIoU Loss

**廣義 IoU 損失** - 用於邊界框迴歸

#### 數學公式

$$GIoU = IoU - \frac{|C - (A \cup B)|}{|C|}$$

其其中：
- $A$ 是預測框
- $B$ 是真實框
- $C$ 是最小包含框
- $IoU = \frac{A \cap B}{A \cup B}$

#### 優勢

| 度量 | 特點 | 問題 |
|------|------|------|
| IoU Loss | 不連續 | 未相交時梯度為 0 |
| GIoU Loss | 連續、可微 | ✓ 推薦 |

#### 使用示例

```python
from models.loss import GIoULoss
import torch

giou_loss = GIoULoss(reduction='mean')

# 預測框 [B, N, 4] (cx, cy, w, h)
pred_boxes = torch.randn(batch_size, num_anchors, 4).abs()

# 真實框 [B, N, 4]
target_boxes = torch.randn(batch_size, num_anchors, 4).abs()

loss = giou_loss(pred_boxes, target_boxes)
```

#### 邊界框格式

- **輸入格式**：(cx, cy, w, h) - 中心坐標和寬高
- **內部轉換**：(x1, y1, x2, y2) - 左上角和右下角坐標

---

### Focal Loss

**焦點損失** - 処理類別不平衡

#### 數學公式

$$FocalLoss = -\alpha(1-p_t)^{\gamma} \log(p_t)$$

其中：
- $p_t$ 是預測的概率
- $\alpha$ 是平衡參數（默認 0.25）
- $\gamma$ 是焦點參數（默認 2.0）

#### 特點

- ✓ 減少易分樣本的貢獻
- ✓ 專注於難分樣本
- ✓ 適合類別不平衡場景
- ✓ 改善小物體檢測

#### 使用示例

```python
from models.loss import FocalLoss
import torch

focal_loss = FocalLoss(alpha=0.25, gamma=2.0, reduction='mean')

pred = torch.randn(batch_size, num_anchors, num_classes)
target = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()

loss = focal_loss(pred, target)
```

---

### 組合損失

**整合多個損失函數** - 完整的檢測損失

#### 包含的損失

```
總損失 = w_cls × 分類損失 + w_conf × 置信度損失 + w_reg × 迴歸損失
```

#### 參數配置

```python
combined_loss = CombinedLoss(
    cls_loss_weight=1.0,      # 分類損失權重
    conf_loss_weight=1.0,     # 置信度損失權重
    reg_loss_weight=2.0,      # 迴歸損失權重（通常更大）
    use_focal=False           # 使用 Focal Loss 進行分類
)
```

#### 使用示例

```python
from models.loss import CombinedLoss
import torch

loss_fn = CombinedLoss(use_focal=False)

# 預測
pred_cls = torch.randn(batch_size, num_anchors, num_classes)
pred_conf = torch.randn(batch_size, num_anchors, 1)
pred_boxes = torch.randn(batch_size, num_anchors, 4)

# 目標（由目標分配器生成）
target_cls = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()
target_conf = torch.randint(0, 2, (batch_size, num_anchors, 1)).float()
target_boxes = torch.randn(batch_size, num_anchors, 4)

# 正樣本掩碼
mask = target_conf.squeeze(-1) > 0.5

result = loss_fn(
    pred_cls, pred_conf, pred_boxes,
    target_cls, target_conf, target_boxes,
    mask=mask
)

print(f"Total Loss: {result['total_loss']:.4f}")
print(f"Cls Loss: {result['cls_loss']:.4f}")
print(f"Conf Loss: {result['conf_loss']:.4f}")
print(f"Reg Loss: {result['reg_loss']:.4f}")
```

---

## 目標分配

目標分配是物體檢測中**最關鍵的一環**。它決定：

1. **哪個預測對應哪個真實框** → 正樣本
2. **哪個預測沒有對應的真實框** → 負樣本
3. **損失的計算方式** → 只在正樣本上計算迴歸損失

### 分配過程

```
輸入：
  - 模型預測 (scores, bboxes) [num_anchors, ...]
  - 真實標籤 (bboxes, classes) [num_gt, ...]

處理：
  1. 計算 IoU 矩陣 [num_anchors, num_gt]
  2. 計算對齐得分（結合置信度和 IoU）
  3. 執行最優分配（OTA）
  4. 標記正/負樣本

輸出：
  - 分配的標籤 [num_anchors, num_classes]
  - 分配的類別 [num_anchors]
  - 分配的邊界框 [num_anchors, 4]
  - 前景掩碼 [num_anchors] (正樣本標記)
```

### 任務對齑分配器

**推薦使用** - 更好的性能

#### 特點

- ✓ 基於任務對齑分數（預測質量 + IoU）
- ✓ 動態 top-k 選擇
- ✓ 最優運輸分配算法 (OTA)
- ✓ 計算複雜但效果最好

#### 對齑得分計算

$$Score = P_{cls}^{\alpha} \times IoU^{\beta}$$

其中：
- $P_{cls}$ 是預測的分類置信度
- $IoU$ 是邊界框 IoU
- $\alpha, \beta$ 是可調參數（默認 1.0, 6.0）

#### 使用示例

```python
from models.loss import TaskAlignedAssigner
import torch

assigner = TaskAlignedAssigner(
    num_classes=80,
    topk=13,
    alpha=1.0,
    beta=6.0
)

# 預測
pred_scores = torch.randn(num_anchors, num_classes)  # [num_anchors, num_classes]
pred_bboxes = torch.randn(num_anchors, 4)            # [num_anchors, 4]

# 真實標籤
gt_bboxes = torch.randn(num_gt, 4)                   # [num_gt, 4]
gt_classes = torch.randint(0, 80, (num_gt,))         # [num_gt]

# 前景候選掩碼
fg_mask = torch.ones(num_anchors, dtype=torch.bool)

# 執行分配
assignment = assigner.assign(
    pred_scores, pred_bboxes, 
    gt_bboxes, gt_classes, 
    fg_mask
)

print(f"Positive samples: {assignment['num_pos']}")
print(f"Assigned labels: {assignment['assigned_labels'].shape}")
print(f"Assigned classes: {assignment['assigned_classes'].shape}")
print(f"Assigned bboxes: {assignment['assigned_bboxes'].shape}")
```

### 簡單分配器

**快速但性能稍遜** - 用於快速驗證

#### 特點

- ✓ 純 IoU 基礎
- ✓ 貪心分配算法
- ✓ 計算速度快
- ✗ 性能稍遜於 OTA

#### 使用示例

```python
from models.loss import SimpleAssigner
import torch

assigner = SimpleAssigner(
    num_classes=80,
    iou_threshold=0.5
)

assignment = assigner.assign(
    pred_scores, pred_bboxes,
    gt_bboxes, gt_classes,
    fg_mask
)
```

---

## 使用示例

### 完整訓練循環

```python
import torch
from models import build_backbone, build_neck, build_head
from models.loss import CombinedLoss, TaskAlignedAssigner

# 初始化模型
backbone, feat_dim = build_backbone('resnet50', pretrained=True)
neck = build_neck({'neck': 'sppf', ...}, in_dim=feat_dim, out_dim=256)
head = build_head({'num_cls_head': 2, ...}, in_dim=256, out_dim=256)

# 初始化損失和分配器
criterion = CombinedLoss(use_focal=False)
assigner = TaskAlignedAssigner(num_classes=80)

# 訓練循環
for images, targets in dataloader:
    # 前向傳播
    backbone_feats = backbone(images)      # [B, C, H, W]
    neck_feats = neck(backbone_feats)      # [B, 256, H, W]
    cls_feat, reg_feat = head(neck_feats)  # [B, N, C], [B, N, 4]
    
    # 展平特徵
    batch_size = images.shape[0]
    cls_preds = cls_feat.reshape(batch_size, -1, 80)
    reg_preds = reg_feat.reshape(batch_size, -1, 4)
    conf_preds = cls_feat.sum(dim=2, keepdim=True).reshape(batch_size, -1, 1)
    
    # 計算損失
    total_loss = 0
    for i in range(batch_size):
        # 目標分配
        assignment = assigner.assign(
            cls_preds[i],
            reg_preds[i],
            targets[i]['bboxes'],
            targets[i]['classes'],
            fg_mask=torch.ones(...)
        )
        
        # 損失計算
        loss_result = criterion(
            cls_preds[i:i+1],
            conf_preds[i:i+1],
            reg_preds[i:i+1],
            assignment['assigned_labels'].unsqueeze(0),
            assignment['fg_mask'].unsqueeze(0).unsqueeze(-1).float(),
            assignment['assigned_bboxes'].unsqueeze(0),
            mask=assignment['fg_mask']
        )
        
        total_loss += loss_result['total_loss']
    
    # 反向傳播
    total_loss.backward()
    optimizer.step()
```

---

## 數學原理

### IoU (Intersection over Union)

$$IoU = \frac{A \cap B}{A \cup B}$$

**問題**：未相交時 $IoU = 0$，梯度消失

### GIoU (Generalized IoU)

$$GIoU = IoU - \frac{|C - (A \cup B)|}{|C|}$$

**解決**：即使框未相交也有梯度

### 類別不平衡問題

在物體檢測中：
- 負樣本（背景）遠多於正樣本（物體）
- 易分樣本（準確預測）遠多於難分樣本

Focal Loss 解決：

$$FL(p_t) = -\alpha_t(1-p_t)^{\gamma}\log(p_t)$$

- 當 $p_t = 0.9$ 時：$(1-0.9)^2 = 0.01$，損失被縮小 100 倍
- 當 $p_t = 0.1$ 時：$(1-0.1)^2 = 0.81$，損失基本保持

### 最優運輸分配 (OTA)

是線性分配問題的求解，使用匈牙利算法的簡化版本。

目標：最大化所有分配的得分之和

$$\max \sum_{i,j} S_{ij} \times A_{ij}$$

其中 $A_{ij} \in \{0,1\}$ 是分配矩陣

---

## 在您的項目中集成

### 步驟 1：更新 models/__init__.py

```python
from .loss import (
    BCELoss, GIoULoss, FocalLoss, CombinedLoss,
    TaskAlignedAssigner, SimpleAssigner
)

__all__ = [
    # ... existing exports ...
    'BCELoss', 'GIoULoss', 'FocalLoss', 'CombinedLoss',
    'TaskAlignedAssigner', 'SimpleAssigner'
]
```

### 步驟 2：創建訓練腳本

```python
# train.py
from models import build_backbone, build_neck, build_head
from models.loss import CombinedLoss, TaskAlignedAssigner

# 您的訓練代碼
```

### 步驟 3：運行測試

```bash
python test_loss.py
```

---

## 性能對比

| 方法 | 類別不平衡處理 | 小物體檢測 | 計算速度 | 推薦用途 |
|------|---|---|---|---|
| BCE | 差 | 差 | ⚡⚡⚡ | 基線 |
| Focal | 好 | 好 | ⚡⚡ | 生產環境 |
| GIoU | N/A | N/A | ⚡⚡ | 邊界框迴歸 |
| 簡單分配 | N/A | N/A | ⚡⚡⚡ | 快速驗證 |
| OTA 分配 | N/A | N/A | ⚡ | 高精度 |

---

## 常見問題

### Q: 什麼時候使用 Focal Loss？
A: 當類別分布嚴重不平衡時（如 COCO），或需要檢測小物體時。

### Q: GIoU Loss vs IoU Loss？
A: GIoU 在所有情況下都優於 IoU，推薦始終使用 GIoU。

### Q: 目標分配對性能影響有多大？
A: 非常大（通常 5-10% mAP 差異）。OTA 通常優於簡單 IoU 分配。

### Q: 如何調整損失權重？
A: 根據數據集特性調整 `reg_loss_weight`（迴歸通常更重要）。

### Q: 能否自定義目標分配策略？
A: 可以，參考 `SimpleAssigner` 實現自己的分配器。

---

測試您的損失函數實現：

```bash
python test_loss.py
```

所有測試應該通過 ✓
