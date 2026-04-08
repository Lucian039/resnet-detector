# 配置指南

## 配置文件位置

配置文件位於 `configs/default_config.yaml`

## 配置結構

### 1. Backbone（主幹網路）配置

```yaml
backbone:
  name: 'resnet50'          # ResNet 版本
  pretrained: false         # 是否使用預訓練權重
```

**支持的版本：**
| 版本 | 層數 | 輸出維度 | 推薦用途 |
|------|------|---------|---------|
| resnet18 | 18 | 512 | 快速推理 |
| resnet34 | 34 | 512 | 輕量級模型 |
| resnet50 | 50 | 2048 | 推薦（平衡性能） |
| resnet101 | 101 | 2048 | 高精度 |
| resnet152 | 152 | 2048 | 最高精度 |

### 2. Neck（頸部網路）配置

```yaml
neck:
  name: 'sppf'              # 頸部類型（目前僅支持 sppf）
  expand_ratio: 0.5         # 中間層擴展比例 (0.0-1.0)
  pooling_size: 5           # MaxPool 核大小，建議奇數
  neck_act: 'silu'          # 激活函數 ('lrelu' / 'silu')
  neck_norm: 'BN'           # 歸一化層 (目前僅 'BN')
```

**expand_ratio 影響：**
- 值越小：模型越輕，計算量越少
- 值越大：模型越重，特徵表達力更強

**pooling_size 建議：**
- 3：輕量級
- 5：標準（推薦）
- 7：更多尺度融合

### 3. Head（檢測頭）配置

```yaml
head:
  name: 'decoupled_head'    # 檢測頭類型
  num_cls_head: 2           # 分類頭層數 (1-4)
  num_reg_head: 2           # 迴歸頭層數 (1-4)
  head_act: 'silu'          # 激活函數
  head_norm: 'BN'           # 歸一化層
  head_depthwise: false     # 是否使用深度卷積
  reg_max: 16               # 迴歸最大值
```

**num_cls_head / num_reg_head 層數選擇：**
- 1-2 層：輕量級模型
- 2-3 層：標準配置（推薦）
- 4+ 層：深層特徵提取

### 4. Training（訓練）配置

```yaml
training:
  batch_size: 16            # 批大小
  epochs: 100               # 訓練輪數
  learning_rate: 0.001      # 學習率
  weight_decay: 0.0005      # 權重衰減
  momentum: 0.9             # 動量
```

### 5. Data（數據）配置

```yaml
data:
  num_classes: 80           # 類別數（COCO=80）
  image_size: 512           # 輸入圖像大小
  train_data: 'path/to/train/data'
  val_data: 'path/to/val/data'
  test_data: 'path/to/test/data'
```

## 常用配置預設

### 輕量級版本（快速推理）

```yaml
backbone:
  name: 'resnet18'
  pretrained: false

neck:
  name: 'sppf'
  expand_ratio: 0.3
  pooling_size: 3
  neck_act: 'lrelu'

head:
  num_cls_head: 1
  num_reg_head: 1
  head_depthwise: true
```

### 標準版本（推薦）

```yaml
backbone:
  name: 'resnet50'
  pretrained: true

neck:
  name: 'sppf'
  expand_ratio: 0.5
  pooling_size: 5
  neck_act: 'silu'

head:
  num_cls_head: 2
  num_reg_head: 2
  head_depthwise: false
```

### 高精度版本

```yaml
backbone:
  name: 'resnet101'
  pretrained: true

neck:
  name: 'sppf'
  expand_ratio: 0.75
  pooling_size: 7

head:
  num_cls_head: 3
  num_reg_head: 3
  head_depthwise: false
```

## 動態配置

### 在 Python 中覆蓋配置

```python
import yaml
from models import build_backbone, build_neck, build_head

# 加載配置
with open('configs/default_config.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

# 覆蓋特定配置
cfg['backbone']['name'] = 'resnet34'
cfg['neck']['expand_ratio'] = 0.75
cfg['head']['num_cls_head'] = 3

# 使用配置
backbone, feat_dim = build_backbone(cfg['backbone']['name'])
neck = build_neck(cfg['neck'], in_dim=feat_dim, out_dim=256)
head = build_head(cfg['head'], in_dim=256, out_dim=256, num_classes=80)
```

## 配置和性能參考

| 配置 | 模型大小 | 推理速度 | 檢測精度 |
|------|---------|---------|---------|
| 輕量級 | ~45MB | 快 ⚡ | 中等 |
| 標準 | ~95MB | 平衡 ⚖️ | 高 ✓ |
| 高精度 | ~170MB | 慢 🐌 | 最高 🏆 |

## 常見配置問題

### Q: 如何加速推理？
A: 降低 `expansion_ratio`，減少 `num_cls_head` 和 `num_reg_head`，使用 `resnet18`。

### Q: 如何提高精度？
A: 增加 `expansion_ratio`，增加頭層數，使用更深的 ResNet（50/101/152）。

### Q: GPU 內存不足？
A: 減少 `batch_size`，降低 `image_size`，使用輕量級配置。

### Q: 應該使用預訓練權重嗎？
A: 是的，通常設置 `pretrained: true` 可以顯著提升性能和收斂速度。
