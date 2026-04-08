# API 文檔

## 目錄

- [Backbone API](#backbone-api)
- [Neck API](#neck-api)
- [Head API](#head-api)
- [Utils API](#utils-api)

---

## Backbone API

### `models.backbone.resnet`

#### `build_backbone(model_name='resnet18', pretrained=False)`

創建 ResNet 主幹網路。

**參數：**
- `model_name` (str): ResNet 版本，可選值：
  - `'resnet18'` - 18 層 ResNet
  - `'resnet34'` - 34 層 ResNet
  - `'resnet50'` - 50 層 ResNet（推薦）
  - `'resnet101'` - 101 層 ResNet
  - `'resnet152'` - 152 層 ResNet
- `pretrained` (bool): 是否加載 ImageNet 預訓練權重，默認 `False`

**返回：**
- `model` (ResNet): ResNet 模型實例
- `feat_dim` (int): 輸出特徵維度

**示例：**
```python
from models import build_backbone

backbone, feat_dim = build_backbone(model_name='resnet50', pretrained=True)
print(f"Output dimension: {feat_dim}")  # Output: 2048
```

#### `ResNet` 類

主幹網路基類。

**屬性：**
- `layer1`, `layer2`, `layer3`, `layer4`: 四個 ResNet 層

**方法：**
- `forward(x)`: 前向傳播
  - 輸入：[B, 3, H, W]
  - 輸出：[B, 2048, H/32, W/32]（ResNet50 為例）

#### `BasicBlock` 類

ResNet18/34 使用的基礎塊。

- 擴展係數：1
- 2 個 3×3 卷積層

#### `Bottleneck` 類

ResNet50/101/152 使用的瓶頸塊。

- 擴展係數：4
- 1×1 → 3×3 → 1×1 結構

---

## Neck API

### `models.neck.sppf`

#### `build_neck(cfg, in_dim, out_dim)`

創建 SPPF 頸部網路。

**參數：**
- `cfg` (dict): 配置字典，包含：
  - `'neck'` (str): 頸部類型，目前支持 `'sppf'`
  - `'expand_ratio'` (float): 擴展比例，默認 0.5
  - `'pooling_size'` (int): 最大池化核大小，默認 5
  - `'neck_act'` (str): 激活函數，`'lrelu'` 或 `'silu'`
  - `'neck_norm'` (str): 歸一化層，目前支持 `'BN'`
- `in_dim` (int): 輸入通道數
- `out_dim` (int): 輸出通道數

**返回：**
- `neck` (SPPF): SPPF 模型實例

**示例：**
```python
from models import build_neck

cfg = {
    'neck': 'sppf',
    'expand_ratio': 0.5,
    'pooling_size': 5,
    'neck_act': 'silu',
    'neck_norm': 'BN'
}
neck = build_neck(cfg, in_dim=2048, out_dim=256)
```

#### `SPPF` 類

空間金字塔池化層。

**參數：**
- `in_dim` (int): 輸入通道數
- `out_dim` (int): 輸出通道數
- `expand_ratio` (float): 中間層擴展比例
- `pooling_size` (int): 最大池化大小
- `act_type` (str): 激活函數類型
- `norm_type` (str): 歸一化層類型

**方法：**
- `forward(x)`: 前向傳播
  - 輸入：[B, in_dim, H, W]
  - 輸出：[B, out_dim, H, W]

---

## Head API

### `models.head.decoupled_head`

#### `build_head(cfg, in_dim, out_dim, num_classes=80)`

創建解耦檢測頭。

**參數：**
- `cfg` (dict): 配置字典，包含：
  - `'num_cls_head'` (int): 分類頭層數
  - `'num_reg_head'` (int): 迴歸頭層數
  - `'head_act'` (str): 激活函數
  - `'head_norm'` (str): 歸一化層
  - `'head_depthwise'` (bool): 是否使用深度卷積
- `in_dim` (int): 輸入通道數
- `out_dim` (int): 輸出通道數
- `num_classes` (int): 類別數，默認 80

**返回：**
- `head` (DecoupledHead): 檢測頭實例

**示例：**
```python
from models import build_head

cfg = {
    'num_cls_head': 2,
    'num_reg_head': 2,
    'head_act': 'silu',
    'head_norm': 'BN',
    'head_depthwise': False,
}
head = build_head(cfg, in_dim=256, out_dim=256, num_classes=80)
```

#### `DecoupledHead` 類

分離的分類和迴歸檢測頭。

**屬性：**
- `cls_feats`: 分類分支
- `reg_feats`: 迴歸分支
- `cls_out_dim`: 分類輸出通道數
- `reg_out_dim`: 迴歸輸出通道數

**方法：**
- `forward(x)`: 前向傳播
  - 輸入：[B, in_dim, H, W]
  - 輸出：(`cls_feat`, `reg_feat`)
    - `cls_feat`: [B, cls_out_dim, H, W]
    - `reg_feat`: [B, reg_out_dim, H, W]

---

## Utils API

### `utils.basic`

#### `Conv` 類

基礎卷積模組 (Conv2d + BatchNorm + Activation)。

**參數：**
- `c1` (int): 輸入通道數
- `c2` (int): 輸出通道數
- `k` (int): 卷積核大小，默認 1
- `s` (int): 步長，默認 1
- `p` (int): 填充大小，默認自動計算 (k // 2)
- `act_type` (str): 激活函數類型
  - `'lrelu'`: LeakyReLU (0.1)
  - `'silu'`: SiLU
- `norm_type` (str): 歸一化層
  - `'BN'`: BatchNorm2d
- `depthwise` (bool): 是否使用深度卷積，默認 False

**方法：**
- `forward(x)`: 前向傳播

**示例：**
```python
from utils.basic import Conv
import torch

conv = Conv(64, 128, k=3, s=1, p=1, act_type='silu', norm_type='BN')
x = torch.randn(2, 64, 32, 32)
y = conv(x)  # [2, 128, 32, 32]
```

---

## 完整示例

```python
import torch
from models import build_backbone, build_neck, build_head

# 1. 構建模型組件
backbone, feat_dim = build_backbone('resnet50', pretrained=False)

cfg_neck = {
    'neck': 'sppf',
    'expand_ratio': 0.5,
    'pooling_size': 5,
    'neck_act': 'silu',
    'neck_norm': 'BN'
}
neck = build_neck(cfg_neck, in_dim=feat_dim, out_dim=256)

cfg_head = {
    'num_cls_head': 2,
    'num_reg_head': 2,
    'head_act': 'silu',
    'head_norm': 'BN',
    'head_depthwise': False,
}
head = build_head(cfg_head, in_dim=256, out_dim=256, num_classes=80)

# 2. 前向傳播
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
backbone = backbone.to(device)
neck = neck.to(device)
head = head.to(device)

image = torch.randn(2, 3, 512, 512).to(device)
features = backbone(image)
features = neck(features)
cls_feat, reg_feat = head(features)

print(f"Classification features: {cls_feat.shape}")
print(f"Regression features: {reg_feat.shape}")
```
