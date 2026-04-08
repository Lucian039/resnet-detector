# 損失函數模塊集成指南

## 🎯 項目更新內容

為 ResNet Detector 添加了完整的損失函數和目標分配模塊。

### 新增文件結構

```
detector_project/
├── models/
│   └── loss/                          # ⭐ 新增
│       ├── __init__.py
│       ├── losses.py                  # 損失函數實現
│       └── assigner.py                # 目標分配實現
├── test_loss.py                       # ⭐ 新增測試
└── docs/
    └── LOSS_AND_ASSIGNMENT.md         # ⭐ 新增文檔
```

---

## 📚 損失函數模塊

### 1. **損失函數模塊** - `models/loss/losses.py`

| 損失函數 | 用途 | 特點 |
|---------|------|------|
| **BCELoss** | 分類/置信度 | 簡單、快速 |
| **GIoULoss** | 邊界框迴歸 | 更好的梯度、推薦 |
| **FocalLoss** | 類別不平衡 | 專注難分樣本 |
| **CombinedLoss** | 完整損失 | 組合三個損失 |

### 2. **目標分配模塊** - `models/loss/assigner.py`

| 分配器 | 用途 | 性能 | 速度 |
|--------|------|------|------|
| **TaskAlignedAssigner** | OTA 分配 | ⭐⭐⭐ 最優 | ⚡ 中等 |
| **SimpleAssigner** | IoU 分配 | ⭐⭐ 良好 | ⚡⚡⚡ 快速 |

---

## 🧮 損失函數對比

### 分類損失

```python
# BCE Loss - 簡單但對不平衡敏感
bce = BCELoss()
loss = bce(pred, target)  # 值：0.69

# Focal Loss - 處理不平衡，focus 在難分樣本
focal = FocalLoss(gamma=2.0)
loss = focal(pred, target)  # 值：0.12 （更小，因為易分樣本被降權）
```

### 邊界框迴歸

```python
# IoU Loss 問題：未相交框梯度為 0
iou_loss = ...  # 值：1.0，但梯度為 0

# GIoU Loss - 解決未相交問題 ✓
giou = GIoULoss()
loss = giou(pred_boxes, target_boxes)  # 值：0.24，∇ 存在
```

---

## 🎲 目標分配

### 什麼是目標分配？

```
預測框 --------┐
              ├─→ [分配模塊] ────→ 決定哪個預測对應哪個真實框
真實框 --------┘                 (正/負樣本標記)
```

### OTA (任務對齊) vs 簡單 IoU

```
簡單 IoU方法：
  1. 計算 IoU 矩陣
  2. 每個 GT 分配 IoU 最高的預測
  3. 完成

任務對齊方法 (OTA)：
  1. 計算 IoU 矩陣
  2. 計算分類置信度
  3. 組合：Score = P_cls^α × IoU^β
  4. 執行最優運輸分配
  5. 動態調整 top-k 閾值
  6. 完成
  
結果：OTA 通常比簡單方法好 5-10% mAP
```

---

## 📊 測試結果

所有測試通過 ✓

```
✓ BCE Loss test passed!
✓ GIoU Loss test passed!
✓ Focal Loss test passed!
✓ Combined Loss test passed!
✓ Task-Aligned Assigner test passed!
✓ Simple Assigner test passed!
✓ Full pipeline test passed!

平均正樣本數 / 批次：19.5
平均損失：3.53
```

---

## 🚀 快速使用

### 最小示例

```python
import torch
from models.loss import CombinedLoss, TaskAlignedAssigner

# 初始化
criterion = CombinedLoss(use_focal=False)
assigner = TaskAlignedAssigner(num_classes=80)

# 預測
pred_cls = torch.randn(num_anchors, 80)
pred_boxes = torch.randn(num_anchors, 4)

# 真實標籤
gt_bboxes = torch.randn(num_gt, 4)
gt_classes = torch.randint(0, 80, (num_gt,))

# 目標分配
assignment = assigner.assign(
    pred_cls, pred_boxes,
    gt_bboxes, gt_classes,
    fg_mask=torch.ones(num_anchors, dtype=torch.bool)
)

# 計算損失
loss = criterion(
    pred_cls.unsqueeze(0),
    torch.ones(1, num_anchors, 1),  # 置信度
    pred_boxes.unsqueeze(0),
    assignment['assigned_labels'].unsqueeze(0),
    assignment['fg_mask'].unsqueeze(0).unsqueeze(-1).float(),
    assignment['assigned_bboxes'].unsqueeze(0),
    mask=assignment['fg_mask']
)

print(f'Total Loss: {loss["total_loss"]:.4f}')
```

---

## 📖 文檔位置

完整文檔：[docs/LOSS_AND_ASSIGNMENT.md](LOSS_AND_ASSIGNMENT.md)

包含：
- 損失函數原理
- 目標分配算法
- 完整代碼示例
- 數學公式
- 性能對比

---

## 🔧 API 速查

### 損失函數

```python
from models.loss import BCELoss, GIoULoss, FocalLoss, CombinedLoss

# BCE 損失
bce = BCELoss(reduction='mean')
loss = bce(pred, target)

# GIoU 損失
giou = GIoULoss(reduction='mean')
loss = giou(pred_boxes, target_boxes)

# Focal 損失
focal = FocalLoss(alpha=0.25, gamma=2.0)
loss = focal(pred, target)

# 組合損失
combined = CombinedLoss(
    cls_loss_weight=1.0,
    conf_loss_weight=1.0,
    reg_loss_weight=2.0,
    use_focal=False
)
result = combined(pred_cls, pred_conf, pred_boxes, ...)
# result 包含：total_loss, cls_loss, conf_loss, reg_loss
```

### 目標分配

```python
from models.loss import TaskAlignedAssigner, SimpleAssigner

# 任務對齊分配 (推薦)
assigner = TaskAlignedAssigner(
    num_classes=80,
    topk=13,
    alpha=1.0,
    beta=6.0
)

# 簡單 IoU 分配
assigner = SimpleAssigner(
    num_classes=80,
    iou_threshold=0.5
)

# 執行分配
assignment = assigner.assign(
    pred_scores,    # [num_anchors, num_classes]
    pred_bboxes,    # [num_anchors, 4]
    gt_bboxes,      # [num_gt, 4]
    gt_classes,     # [num_gt]
    fg_mask         # [num_anchors]
)

# 返回結果
# - assigned_labels: [num_anchors, num_classes]
# - assigned_classes: [num_anchors]
# - assigned_bboxes: [num_anchors, 4]
# - fg_mask: [num_anchors]
# - num_pos: int (正樣本數)
```

---

## ✅ 驗證安裝

運行測試驗證模塊正常工作：

```bash
python test_loss.py
```

預期輸出：
```
✓ All tests completed successfully! ✓
```

---

## 📝 下一步

1. ✓ 損失函數模塊 - 已完成
2. ⬜ 訓練循環 - 即將推出
3. ⬜ 推理管道 - 即將推出
4. ⬜ 評估指標 - 即將推出

---

## 🎓 學習資源

### 推薦論文

1. **Focal Loss** - "Focal Loss for Dense Object Detection" (Lin et al., 2017)
2. **GIoU** - "Generalized Intersection over Union" (Rezatofighi et al., 2019)
3. **OTA** - "OTA: Optimal Transport Assignment" (Ge et al., 2021)

### 實現細節

- GIoU 計算：見 `models/loss/losses.py`
- OTA 分配：見 `models/loss/assigner.py`
- 完整示例：見 `test_loss.py`

---

## 🐛 常見問題

**Q: 應該使用哪個分配器？**
A: 優先使用 `TaskAlignedAssigner`（更好的性能），如需快速驗證用 `SimpleAssigner`。

**Q: 如何調整損失權重？**
A: 根據數據集調整 `CombinedLoss` 的權重，通常 `reg_loss_weight` 設更大。

**Q: 邊界框格式是什麼？**
A: 支持 (cx, cy, w, h)，內部自動轉換為 (x1, y1, x2, y2)。

**Q: 什麼時候使用 Focal Loss？**
A: 類別不平衡嚴重或需要檢測小物體時。

---

## 📞 技術支持

- 詳細文檔：[LOSS_AND_ASSIGNMENT.md](LOSS_AND_ASSIGNMENT.md)
- 代碼實現：[models/loss/](../models/loss/)
- 測試案例：[test_loss.py](../test_loss.py)

---

**模塊完成度：100% ✓**
