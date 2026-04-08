"""
推理後處理文檔
座標解碼、NMS 和完整後處理管道
"""

# 推理後處理文檔

## 概述

後處理是目標檢測模型的最後一步，負責將原始模型輸出轉換為可用的檢測結果。本模組包括：

1. **座標解碼** - 特徵圖座標 → 原始影像座標
2. **NMS (非極大值抑制)** - 過濾重疊的低置信度框
3. **Soft-NMS** - 保留所有框但降低重疊框的置信度
4. **結果格式化** - 轉換為易讀的格式

---

## 架構概覽

```
模型輸出
   ↓
座標解碼器 (Decoder)
   ├─ 中心 → 角落格式轉換
   ├─ 步長縮放
   └─ 邊界夾緊
   ↓
NMS 處理器
   ├─ 置信度過濾
   ├─ 按類別 NMS
   └─ 結果限制
   ↓
結果格式化
   └─ 易讀格式輸出
```

---

## 座標解碼

### 概念

目標檢測模型通常在特徵圖空間工作，需要將預測的座標轉換回原始影像空間。

#### 轉換步驟

**第 1 步：中心格式 → 角落格式**

```
輸入：(cx, cy, w, h)  // 中心座標和寬高
輸出：(x1, y1, x2, y2)  // 左上和右下角

x1 = cx - w/2
y1 = cy - h/2
x2 = cx + w/2
y2 = cy + h/2
```

**第 2 步：步長縮放**

```
特徵圖座標 * 步長 = 原始影像座標

stride = 1, 2, 4, 8, 16, 32 (取決於網路架構)
```

**第 3 步：邊界夾緊**

```
x1 = clamp(x1, 0, image_width)
y1 = clamp(y1, 0, image_height)
x2 = clamp(x2, 0, image_width)
y2 = clamp(y2, 0, image_height)
```

### 使用方法

#### 方式 1：使用 Decoder 類別

```python
from models.postprocessing import Decoder

# 建立解碼器
decoder = Decoder(input_size=416, output_size=52)

# 輸入預測 (cx, cy, w, h, conf, class_id)
predictions = torch.tensor([
    [26.0, 26.0, 10.0, 10.0, 0.95, 0.0],
    [52.0, 52.0, 20.0, 20.0, 0.87, 1.0],
], dtype=torch.float32)

# 座標解碼
decoded = decoder.decode(predictions, stride=8)
# 輸出：(x1, y1, x2, y2, conf, class_id)
```

#### 方式 2：快速解碼函數

```python
from models.postprocessing import decode_predictions

decoded = decode_predictions(
    predictions,
    input_size=416,
    output_size=52,
    stride=8
)
```

### 參數說明

| 參數 | 說明 | 範例 |
|------|------|------|
| `input_size` | 模型輸入大小 | 416 |
| `output_size` | 特徵圖輸出大小 | 52 |
| `stride` | 特徵圖步長 | 8 |
| `image_sizes` | 原始影像大小 (h, w) | (416, 416) |

---

## 非極大值抑制 (NMS)

### 概念

NMS 用於移除重疊且置信度低的邊界框，保留高置信度的檢測。

#### 算法流程

```
1. 過濾低置信度框
   ↓
2. 按類別分組
   ↓
3. 對每個類別應用 NMS
   ├─ 按置信度排序
   ├─ 計算 IoU（交並比）
   └─ 移除重疊框
   ↓
4. 限制最大檢測數
```

### 使用方法

#### 方式 1：NMSProcessor 類別

```python
from models.postprocessing import NMSProcessor

# 建立 NMS 處理器
nms = NMSProcessor(
    iou_threshold=0.5,      # IoU 閾值
    conf_threshold=0.5,     # 置信度閾值
    max_detections=300      # 最大檢測數
)

# 解碼後的檢測 (x1, y1, x2, y2, conf, class_id)
detections = torch.tensor([
    [100.0, 100.0, 200.0, 200.0, 0.95, 0.0],
    [110.0, 110.0, 210.0, 210.0, 0.7, 0.0],
    [300.0, 300.0, 400.0, 400.0, 0.85, 1.0],
], dtype=torch.float32)

# 應用 NMS
result = nms.process(detections)
```

#### 方式 2：快速 NMS 函數

```python
from models.postprocessing import apply_nms

result = apply_nms(
    detections,
    iou_threshold=0.5,
    conf_threshold=0.5
)
```

### 參數說明

| 參數 | 說明 | 推薦值 |
|------|------|--------|
| `iou_threshold` | IoU 閾值，高 = 保留更多框 | 0.5 |
| `conf_threshold` | 最小置信度 | 0.5 |
| `max_detections` | 最多保留的檢測數 | 300 |

### IoU (交並比) 計算

```
交集面積 = 兩個框重疊的面積
並集面積 = 兩個框的總面積 - 交集面積

IoU = 交集面積 / 並集面積
```

---

## Soft-NMS

### 概念

傳統 NMS 會移除重疊框，而 Soft-NMS 保留所有框但降低重疊框的置信度。

#### 算法

```
對於每個檢測框：
  若存在更高置信度的框且 IoU > 閾值：
    新置信度 = 舊置信度 * exp(-IoU² / σ)
  保留該框
```

### 使用方法

```python
from models.postprocessing import SoftNMS

soft_nms = SoftNMS(
    iou_threshold=0.5,
    sigma=0.5,
    score_threshold=0.001
)

# 應用 Soft-NMS
result = soft_nms.process(detections)
```

### 對比：NMS vs Soft-NMS

| 特徵 | NMS | Soft-NMS |
|------|-----|----------|
| 框數 | 減少 | 保持 |
| 置信度 | 保持 | 降低 |
| 運算量 | 低 | 中等 |
| 使用場景 | 標準檢測 | 需要完整預測 |

---

## 完整後處理管道

### PostProcessor 類別

結合座標解碼、NMS 和結果格式化的完整後處理。

```python
from models.postprocessing import PostProcessor

# 建立後處理器
postprocessor = PostProcessor(
    input_size=416,
    output_size=52,
    iou_threshold=0.5,
    conf_threshold=0.5,
    max_detections=300,
    use_soft_nms=False
)

# 模型預測 (cx, cy, w, h, conf, class_id)
predictions = torch.tensor([...], dtype=torch.float32)

# 完整後處理
results = postprocessor(predictions, stride=8)

# 結果結構
# {
#     'boxes': [num_detections, 4],      # x1, y1, x2, y2
#     'scores': [num_detections],         # 置信度
#     'class_ids': [num_detections],      # 類別 ID
#     'detections': [num_detections, 6]   # 完整檢測
# }
```

### 結果格式化

```python
# 將張量結果轉換為易讀格式
class_names = ['person', 'car', 'dog']
formatted = postprocessor.format_results(results, class_names)

# 輸出
# [
#     {
#         'index': 0,
#         'x1': 158.0, 'y1': 158.0,
#         'x2': 258.0, 'y2': 258.0,
#         'width': 100.0, 'height': 100.0,
#         'score': 0.95,
#         'class_id': 0,
#         'class_name': 'person'
#     },
#     ...
# ]
```

---

## 完整推理流程例子

### 步驟 1：前向傳播

```python
import torch
from models.backbone import build_backbone
from models.neck import build_neck
from models.head import build_head
from data.datasets import DummyDataset
from data.dataloader import DataLoaderFactory

# 建立模型
backbone = build_backbone('resnet50')
neck = build_neck()
head = build_head()

# 建立資料加載
dataset = DummyDataset(num_samples=10)
loader = DataLoaderFactory.create_test_dataloader(dataset, batch_size=1)

# 前向傳播
for images, _ in loader:
    features = backbone(images)
    features = neck(features)
    predictions = head(features)  # [1, max_predictions, 6]
    
    print(f"模型預測形狀: {predictions.shape}")
    break
```

### 步驟 2：後處理

```python
from models.postprocessing import PostProcessor

# 建立後處理器
postprocessor = PostProcessor(
    input_size=416,
    output_size=52,
    iou_threshold=0.5,
    conf_threshold=0.5
)

# 後處理
results = postprocessor(
    predictions[0],  # 移除批次維度
    stride=8
)

# 檢查輸出
print(f"檢測數: {len(results['boxes'])}")
print(f"置信度: {results['scores']}")
print(f"類別: {results['class_ids']}")
```

### 步驟 3：結果可視化

```python
import cv2
import numpy as np

# 載入原始影像
image = cv2.imread('image.jpg')
h, w = image.shape[:2]

# 格式化結果
class_names = ['person', 'car', 'dog']
formatted_results = postprocessor.format_results(results, class_names)

# 畫框
for det in formatted_results:
    x1, y1, x2, y2 = int(det['x1']), int(det['y1']), int(det['x2']), int(det['y2'])
    score = det['score']
    class_name = det['class_name']
    
    # 繪製邊界框
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    
    # 繪製標籤
    label = f"{class_name}: {score:.2f}"
    cv2.putText(image, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

# 保存結果
cv2.imwrite('result.jpg', image)
```

---

## 高級用法

### 多尺度預測

```python
# 來自不同層級的預測
predictions_stride8 = predictions_p3    # [N, 6]
predictions_stride16 = predictions_p4   # [N, 6]
predictions_stride32 = predictions_p5   # [N, 6]

# 分別解碼
decoder = Decoder(input_size=416, output_size=52)
decoded_8 = decoder.decode(predictions_stride8, stride=8)
decoded_16 = decoder.decode(predictions_stride16, stride=16)
decoded_32 = decoder.decode(predictions_stride32, stride=32)

# 合併
all_predictions = torch.cat([decoded_8, decoded_16, decoded_32], dim=0)

# 單次 NMS
results = postprocessor.nms.process(all_predictions)
```

### 自定義後處理流程

```python
from models.postprocessing import Decoder, NMSProcessor

# 自定義流程
decoder = Decoder(input_size=416, output_size=52)
nms = NMSProcessor(iou_threshold=0.6)  # 更嚴格

# 步驟 1：解碼
predictions = model(images)
decoded = decoder.decode(predictions, stride=8)

# 步驟 2：自定義過濾（例如：按面積）
valid_mask = (decoded[:, 2] - decoded[:, 0]) * (decoded[:, 3] - decoded[:, 1]) > 100
filtered = decoded[valid_mask]

# 步驟 3：NMS
results = nms.process(filtered)
```

### 置信度量化

```python
# 獲取按置信度排序的檢測
results = postprocessor(predictions, stride=8)
sorted_indices = torch.argsort(results['scores'], descending=True)

# 只取前 N 個
top_n = 10
top_indices = sorted_indices[:top_n]

filtered_results = {
    'boxes': results['boxes'][top_indices],
    'scores': results['scores'][top_indices],
    'class_ids': results['class_ids'][top_indices],
}
```

---

## 性能優化

### 提速技巧

1. **批處理 NMS**
   - 使用 GPU 加速 IoU 計算
   - torch.cdist 計算距離矩陣

2. **快速 IoU**
   - 預先計算框面積
   - 使用向量化操作

3. **早期終止**
   - 達到 max_detections 時停止
   - 預先排序並限制候選框數

### 性能基準

| 操作 | 輸入數量 | 耗時 |
|------|---------|------|
| 座標解碼 | 1000 | ~1ms |
| NMS | 1000 | ~5ms |
| 結果格式化 | 100 | ~1ms |

---

## 故障排除

### 問題 1：邊界框超出影像

**原因**：解碼時未進行邊界夾緊

**解決方案**：
```python
decoded = decoder.decode(
    predictions,
    image_sizes=[(height, width)],  # 傳遞影像大小
    stride=8
)
```

### 問題 2：NMS 移除了太多框

**原因**：IoU 閾值過低

**解決方案**：
```python
nms = NMSProcessor(iou_threshold=0.7)  # 增加閾值
```

### 問題 3：檢測結果置信度不一致

**原因**：未應用 Soft-NMS，某些框未通過過濾

**解決方案**：
```python
postprocessor = PostProcessor(
    use_soft_nms=True,  # 啟用 Soft-NMS
    conf_threshold=0.3  # 降低閾值
)
```

---

## API 參考

### Decoder

```python
class Decoder:
    def decode(predictions, image_sizes=None, stride=1) -> Tensor
    def decode_batch(predictions_list, image_sizes, strides) -> List[Tensor]
```

### NMSProcessor

```python
class NMSProcessor:
    def apply_nms(boxes, scores, class_ids) -> Tensor
    def process(detections) -> Tensor
```

### SoftNMS

```python
class SoftNMS:
    def process(detections) -> Tensor
    def compute_iou(box1, box2) -> float
```

### PostProcessor

```python
class PostProcessor:
    def __call__(predictions, image_sizes=None, stride=1) -> Dict
    def format_results(results, class_names=None) -> List[Dict]
```

---

## 參考資源

- NMS 算法：[Faster R-CNN](https://arxiv.org/abs/1506.01497)
- Soft-NMS：[Improving Object Detection With One Line of Code](https://arxiv.org/abs/1704.04503)
- IoU 評估：[Mean Average Precision (mAP)](https://github.com/rafaelpadilla/Object-Detection-Metrics)

---

## 下一步

查看其他文檔：
- [`API.md`](API.md) - 完整 API 參考
- [`DATA_LOADING.md`](DATA_LOADING.md) - 數據加載管道
- [`LOSS_AND_ASSIGNMENT.md`](LOSS_AND_ASSIGNMENT.md) - 損失函數和目標分配
