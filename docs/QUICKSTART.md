# 快速開始指南

## 安裝

### 1. 克隆倉庫
```bash
git clone https://github.com/Lucian039/resnet-detector.git
cd resnet-detector
```

### 2. 創建虛擬環境（可選）
```bash
conda create -n detector python=3.9
conda activate detector
```

### 3. 安裝依賴
```bash
pip install -r requirements.txt
```

## 驗證安裝

運行測試腳本確認安裝成功：

```bash
python test.py
```

預期輸出：
```
==================================================
   ResNet Detection Model Test Suite
==================================================

Testing Backbone (ResNet50)
...
All tests completed successfully! ✓
```

## 基本使用

### 示例 1：構建 ResNet50 檢測器

```python
import torch
from models import build_backbone, build_neck, build_head

# 構建主幹網路
backbone, feat_dim = build_backbone(model_name='resnet50', pretrained=False)

# 構建頸部網路
cfg = {
    'neck': 'sppf',
    'expand_ratio': 0.5,
    'pooling_size': 5,
    'neck_act': 'silu',
    'neck_norm': 'BN'
}
neck = build_neck(cfg, in_dim=feat_dim, out_dim=256)

# 構建檢測頭
head_cfg = {
    'num_cls_head': 2,
    'num_reg_head': 2,
    'head_act': 'silu',
    'head_norm': 'BN',
    'head_depthwise': False,
}
head = build_head(cfg=head_cfg, in_dim=256, out_dim=256, num_classes=80)

# 前向傳播
image = torch.randn(2, 3, 512, 512)
x = backbone(image)              # [2, 2048, 16, 16]
x = neck(x)                      # [2, 256, 16, 16]
cls_feat, reg_feat = head(x)    # 分類和迴歸特徵
```

### 示例 2：使用預訓練權重

```python
from models import build_backbone

# 加載 ImageNet 預訓練權重
backbone, feat_dim = build_backbone(
    model_name='resnet50', 
    pretrained=True
)
```

### 示例 3：選擇不同的 ResNet 版本

```python
from models import build_backbone

# 支持的版本
models = ['resnet18', 'resnet34', 'resnet50', 'resnet101', 'resnet152']

for model_name in models:
    backbone, feat_dim = build_backbone(model_name=model_name)
    print(f"{model_name}: output dim = {feat_dim}")
```

## 配置文件

編輯 `configs/default_config.yaml` 自定義模型參數：

```yaml
# 主幹網路
backbone:
  name: 'resnet50'
  pretrained: false

# 頸部網路
neck:
  name: 'sppf'
  expand_ratio: 0.5
  pooling_size: 5
  neck_act: 'silu'
  neck_norm: 'BN'

# 檢測頭
head:
  name: 'decoupled_head'
  num_cls_head: 2
  num_reg_head: 2
  head_act: 'silu'
  head_norm: 'BN'
  head_depthwise: false

# 數據配置
data:
  num_classes: 80
  image_size: 512
```

## 常見問題

### Q: 如何更換主幹網路？
A: 修改 `build_backbone()` 中的 `model_name` 參數為 'resnet18'、'resnet34' 等。

### Q: 支持 GPU 訓練嗎？
A: 是的。將模型和數據移到 GPU：
```python
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = model.to(device)
```

### Q: 如何調整輸出通道數？
A: 在 `build_neck()` 中修改 `out_dim` 參數。

## 下一步

- 查看 [API 文檔](API.md) 了解各模塊細節
- 查看 [配置指南](CONFIG.md) 自定義參數
- 查看 [貢獻指南](CONTRIBUTING.md) 參與開發
