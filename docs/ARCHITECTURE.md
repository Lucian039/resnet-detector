# 項目架構設計文檔

## 概述

ResNet Detector 是一個模塊化、易於擴展的 PyTorch 目標檢測框架。本文檔說明其架構設計原則和實現細節。

## 設計原則

### 1. 模塊化（Modularity）
每個組件（Backbone、Neck、Head）都是獨立的模塊，可以靈活組合和替換。

### 2. 易擴展性（Extensibility）
新的組件可以輕鬆添加到框架中，無需修改現有代碼。

### 3. 清晰性（Clarity）
代碼結構清晰，易於理解和維護。

### 4. 靈活配置（Flexibility）
支持通過配置文件自定義模型參數。

## 整體架構

```
Input Image
    ↓
[Backbone] ResNet
    ↓
[Neck] SPPF
    ↓
[Head] DecoupledHead
    ├─ [Classification Branch]
    └─ [Regression Branch]
    ↓
Output Features
```

## 各組件詳細設計

### Backbone 架構

```
ResNet
├── Initial Conv (7×7, stride=2)
├── MaxPool (stride=2)
├── Layer1 (stride=1)
├── Layer2 (stride=2)
├── Layer3 (stride=2)
└── Layer4 (stride=2)
    ↓
Output: [B, C, H/32, W/32]
```

**設計特點：**
- 支持多個 ResNet 版本（18 到 152 層）
- 模塊化block結構（BasicBlock / Bottleneck）
- 支持預訓練權重加載
- 自適應特徵維度（512 或 2048）

### Neck 架構

```
Input Features [B, in_dim, H, W]
    ↓
[1×1 Conv] → inter_dim
    ↓
[MaxPool × 3 with different outputs]
    ├─ y1 = MaxPool(x)        → [B, inter_dim, H, W]
    ├─ y2 = MaxPool(y1)       → [B, inter_dim, H, W]
    └─ y3 = MaxPool(y2)       → [B, inter_dim, H, W]
    ↓
[Concatenate] (x, y1, y2, y3) → [B, inter_dim×4, H, W]
    ↓
[1×1 Conv] → out_dim
    ↓
Output: [B, out_dim, H, W]
```

**優點：**
- 多尺度特徵融合
- 計算效率高
- 有效擴大感受野

### Head 架構

```
Input Features [B, in_dim, H, W]
    ├─────────────────────────┤
    ↓                         ↓
[Classification Branch]   [Regression Branch]
    ↓                         ↓
[Conv 3×3] ×N             [Conv 3×3] ×N
    ↓                         ↓
[Conv 3×3]                [Conv 3×3]
    ↓                         ↓
[B, num_classes, H, W]    [B, 64, H, W]
```

**優點：**
- 分離分類和迴歸任務
- 獨立優化每個任務
- 更靈活的損失函數設計

## 模塊間通信

### 數據流

```python
# 定義模型
backbone, feat_dim = build_backbone('resnet50')
neck_cfg = {...}
neck = build_neck(neck_cfg, in_dim=feat_dim, out_dim=256)
head_cfg = {...}
head = build_head(head_cfg, in_dim=256, out_dim=256)

# 前向傳播
x = image                      # Input: [B, 3, 512, 512]
x = backbone(x)                # Backbone output: [B, 2048, 16, 16]
x = neck(x)                    # Neck output: [B, 256, 16, 16]
cls_feat, reg_feat = head(x)   # Head output: (cls, reg)
```

### 通道匹配

模塊間必須保證通道匹配：

```
Backbone output dim
    ↓
    └─→ Neck input dim ✓
        ↓
        Neck output dim = Head input dim ✓
```

## 擴展指南

### 添加新的 Backbone

```python
# models/backbone/new_backbone.py
import torch.nn as nn

class NewBackbone(nn.Module):
    def __init__(self, ...):
        super().__init__()
        # 構建網絡
    
    def forward(self, x):
        # 前向傳播
        return features

def build_new_backbone(...):
    """構建函數"""
    model = NewBackbone(...)
    feat_dim = ...
    return model, feat_dim
```

### 添加新的 Neck

```python
# models/neck/new_neck.py
import torch.nn as nn

class NewNeck(nn.Module):
    def __init__(self, in_dim, out_dim, ...):
        super().__init__()
        # 構建頸部網路
    
    def forward(self, x):
        # 前向傳播
        return features

def build_new_neck(cfg, in_dim, out_dim):
    """構建函數"""
    return NewNeck(in_dim, out_dim, ...)
```

## 性能優化

### 1. 計算效率
- 使用 1×1 卷積進行通道調整
- 使用 MaxPool 替代昂貴的操作
- 支持深度卷積降低參數

### 2. 內存效率
- 特徵共享而非複製
- 原位操作（in-place）
- 適當的特徵維度設置

### 3. 推理速度
- 減少 Neck 層數
- 降低中間特徵維度
- 使用輕量級 Backbone

## 配置管理

### 配置層級

```
1. 默認配置 (configs/default_config.yaml)
   ↓
2. 代碼中覆蓋 (build function parameters)
   ↓
3. 運行時動態配置 (function arguments)
```

### 配置流程

```python
# 示例：如何實現配置系統
cfg = load_config('configs/default_config.yaml')
cfg.backbone.name = 'resnet34'  # 動態覆蓋
model = build_model_from_config(cfg)
```

## 測試策略

### 單元測試
```python
# 測試各個模塊
def test_backbone():
    model = build_backbone('resnet50')
    x = torch.randn(2, 3, 512, 512)
    y = model(x)
    assert y.shape == expected_shape
```

### 集成測試
```python
# 測試完整管道
def test_full_pipeline():
    backbone = build_backbone(...)
    neck = build_neck(...)
    head = build_head(...)
    x = torch.randn(...)
    # 測試完整前向傳播
```

### 回歸測試
```python
# 確保更新不破壞現有功能
def test_backward_compatibility():
    # 測試舊 API 仍然有效
```

## 文件組織

```
detector_project/
├── models/              # 模型組件
│   ├── backbone/       # Backbone 實現
│   ├── neck/           # Neck 實現
│   ├── head/           # Head 實現
│   └── __init__.py     # 模塊導出
├── utils/              # 工具函數
│   ├── basic.py        # 基礎組件
│   └── __init__.py
├── configs/            # 配置文件
├── docs/               # 文檔
├── test.py             # 測試入口
├── requirements.txt    # 依賴列表
└── README.md          # 項目說明
```

## 未來擴展方向

1. **更多 Backbone**：Vision Transformer、MobileNet 等
2. **更多 Neck**：FPN、PAN 等
3. **更多 Head**：FCOS、CornerNet 等
4. **訓練管道**：完整的訓練代碼
5. **推理引擎**：ONNX、TensorRT 支持
6. **量化和剪枝**：模型壓縮技術

## 性能基準

| 配置 | 模型大小 | FLOPs | 推理時間 |
|------|---------|-------|---------|
| ResNet18 | ~45MB | ~8G | 40ms |
| ResNet50 | ~95MB | ~40G | 100ms |
| ResNet101 | ~160MB | ~75G | 180ms |

*注：推理時間基於 V100 GPU，輸入 512×512*
