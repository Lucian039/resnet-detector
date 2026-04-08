# 貢獻指南

歡迎貢獻代碼和改進建議！

## 開發流程

### 1. Fork 和克隆

```bash
# Fork 倉庫到您的 GitHub 賬戶
# 克隆您的 fork
git clone https://github.com/YOUR_USERNAME/resnet-detector.git
cd resnet-detector

# 添加上游倉庫
git remote add upstream https://github.com/Lucian039/resnet-detector.git
```

### 2. 創建功能分支

```bash
# 從主分支創建功能分支
git fetch upstream
git checkout -b feature/your-feature-name upstream/main
```

### 3. 開發和測試

```bash
# 安裝開發依賴
pip install -r requirements.txt

# 進行代碼更改
# 運行測試確保代碼正常
python test.py

# 添加新功能時，請添加相應測試
```

### 4. 提交更改

```bash
# 提交代碼
git add .
git commit -m "描述您的更改"

# 推送到您的 fork
git push origin feature/your-feature-name
```

### 5. 創建 Pull Request

在 GitHub 上創建 Pull Request，詳細描述您的更改。

## 代碼規範

### Python 代碼風格

遵循 PEP 8 規範：

```python
# ✓ 好的示例
class MyModel(nn.Module):
    """清晰的類文檔字符串"""
    
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3)
    
    def forward(self, x):
        """前向傳播方法"""
        return self.conv(x)

# ✗ 不好的示例
class MyModel(nn.Module):
    def __init__(self,in_channels,out_channels):
        super().__init__()
        self.conv=nn.Conv2d(in_channels,out_channels,kernel_size=3)
    def forward(self,x):
        return self.conv(x)
```

### 命名規範

- **類名**：使用 PascalCase（例：`ResNet`, `SPPF`）
- **函數名**：使用 snake_case（例：`build_backbone`, `forward`）
- **常數名**：使用 UPPER_SNAKE_CASE（例：`MAX_POOL_SIZE`）
- **私有成員**：以下劃線開頭（例：`_make_layer`）

### 文檔字符串

```python
def build_backbone(model_name='resnet18', pretrained=False):
    """構建 ResNet 主幹網路。
    
    Args:
        model_name (str): ResNet 版本，可選值為 'resnet18', 'resnet34', 
                         'resnet50', 'resnet101', 'resnet152'
        pretrained (bool): 是否加載 ImageNet 預訓練權重，默認 False
    
    Returns:
        tuple: (model, feat_dim)
            - model (ResNet): ResNet 模型實例
            - feat_dim (int): 輸出特徵維度
    
    Raises:
        ValueError: 當 model_name 不支持時
    
    Example:
        >>> backbone, feat_dim = build_backbone('resnet50', pretrained=True)
        >>> print(feat_dim)
        2048
    """
```

## 添加新功能

### 添加新的 Backbone

1. 在 `models/backbone/` 中創建新文件
2. 實現模型類
3. 添加 build 函數
4. 在 `models/backbone/__init__.py` 中導出
5. 在 `models/__init__.py` 中導出
6. 添加測試

### 添加新的 Neck

類似上述步驟，在 `models/neck/` 中創建。

### 添加新的 Head

類似上述步驟，在 `models/head/` 中創建。

## 測試要求

### 運行測試

```bash
python test.py
```

### 編寫測試

```python
# test_new_feature.py
import torch
from models import build_new_feature

def test_new_feature():
    """測試新功能"""
    model = build_new_feature()
    x = torch.randn(2, 3, 512, 512)
    y = model(x)
    assert y.shape == torch.Size([2, C, H, W])
    print("✓ Test passed!")
```

## 文檔更新

添加新功能時，請同時更新相應文檔：

- **API 文檔**：`docs/API.md`
- **配置指南**：`docs/CONFIG.md`
- **README**：`README.md`

## 提交消息規範

使用清晰、簡潔的提交消息：

```
# ✓ 好的提交消息
feat: add ResNet backbone with pretrained weights
fix: resolve SPPF pooling size issue
docs: update API documentation

# ✗ 不好的提交消息
aaa
update
fix bug
```

### 提交消息格式

```
<type>: <subject>

<body>

<footer>
```

**Type：**
- `feat`: 新功能
- `fix`: Bug 修復
- `docs`: 文檔更新
- `style`: 代碼格式調整
- `refactor`: 代碼重構
- `test`: 測試相關
- `chore`: 其他雜項

## 報告 Issue

發現 Bug 或有改進建議？

1. 檢查是否已存在相關 Issue
2. 創建新 Issue，包含：
   - 清晰的標題
   - 詳細的描述
   - 復現步驟
   - 預期行為 vs 實際行為
   - 系統信息（Python 版本、PyTorch 版本等）

## 行為守則

- 尊重他人的意見和代碼
- 提供建設性的反饋
- 不進行騷擾或泄露隱私信息
- 專業友好地進行溝通

## 許可證

通過提交代碼，您同意您的貢獻將在 MIT 許可證下發布。

## 聯繫方式

- GitHub Issues：報告 Bug 和功能請求
- GitHub Discussions：進行討論和提問

感謝您的貢獻！
