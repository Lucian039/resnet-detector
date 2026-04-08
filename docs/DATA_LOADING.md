"""
數據加載管道文檔
詳細說明 Dataset、DataLoader 和增強的使用方法
"""

# 数据加载管道文档

## 概述

本项目提供了完整的数据加载管道，支持：
- **PASCAL VOC** 格式 (XML 配置)
- **MS COCO** 格式 (JSON 配置)
- **虚拟数据集** (用于测试)

数据管道包括：
1. 数据集类 (Dataset)
2. 数据增强 (Augmentation)
3. 自定义 collate_fn (可处理可变长度边界框)
4. DataLoader 工厂类 (简化 DataLoader 创建)

---

## 模块结构

```
data/
├── augmentation.py   # 13+ 个数据增强转换
├── datasets.py       # VOC、COCO、虚拟数据集类
├── dataloader.py     # 自定义 collate_fn 和 DataLoaderFactory
└── __init__.py
```

---

## 快速开始

### 1. 使用虚拟数据集 (推荐用于测试)

```python
from data.datasets import DummyDataset
from data.dataloader import DataLoaderFactory

# 创建虚拟数据集
dataset = DummyDataset(
    num_samples=100,
    image_size=(416, 416),
    num_objects_per_image=3,
    num_classes=80
)

# 创建 DataLoader
train_loader = DataLoaderFactory.create_train_dataloader(
    dataset,
    batch_size=32,
    num_workers=4  # Windows 上使用 0
)

# 迭代批次
for images, batch_targets in train_loader:
    print(f"Images shape: {images.shape}")  # [B, 3, H, W]
    print(f"Batch targets: {len(batch_targets)}")  # B 个目标列表
    break
```

### 2. 使用 PASCAL VOC 数据集

目录结构：
```
VOC2012/
├── JPEGImages/              # 图像文件
├── Annotations/             # XML 注释文件
└── ImageSets/Main/
    ├── train.txt            # 训练图像 ID
    ├── val.txt              # 验证图像 ID
    └── test.txt
```

代码：
```python
from data.datasets import VOCDataset
from data.dataloader import DataLoaderFactory

# 创建 VOC 数据集
train_dataset = VOCDataset(
    data_dir='path/to/VOC2012',
    data_split='train',
    year='2012',
    augment_type='train'  # 'train', 'val', or 'test'
)

val_dataset = VOCDataset(
    data_dir='path/to/VOC2012',
    data_split='val',
    augment_type='val'
)

# 创建 DataLoader
train_loader = DataLoaderFactory.create_train_dataloader(
    train_dataset,
    batch_size=32,
    num_workers=4
)

val_loader = DataLoaderFactory.create_val_dataloader(
    val_dataset,
    batch_size=32,
    num_workers=4
)
```

### 3. 使用 MS COCO 数据集

目录结构：
```
COCO/
├── train2017/               # 训练图像
├── val2017/                 # 验证图像
└── annotations/
    ├── instances_train2017.json
    └── instances_val2017.json
```

代码：
```python
from data.datasets import COCODataset
from data.dataloader import DataLoaderFactory

# 创建 COCO 数据集
train_dataset = COCODataset(
    data_dir='path/to/COCO',
    data_split='train',
    year='2017',
    augment_type='train'
)

val_dataset = COCODataset(
    data_dir='path/to/COCO',
    data_split='val',
    augment_type='val'
)

# 创建 DataLoader
train_loader = DataLoaderFactory.create_train_dataloader(
    train_dataset,
    batch_size=32,
    num_workers=4
)
```

---

## 批次数据格式

### 输入
```python
images: torch.Tensor
  - 形状: [batch_size, 3, height, width]
  - 数据类型: float32
  - 值范围: ImageNet 标准化后的范围 [ approx. -2 to +2]

batch_targets: List[List[Dict]]
  - 外列表长度: batch_size
  - 内列表：每个图像的目标列表
  - 每个目标字典包含：
    {
        'class': int,           # 类别索引 (0 到 num_classes-1)
        'class_name': str,      # 类别名称
        'bbox': [cx, cy, w, h]  # 中心格式的边界框
                                # cx, cy: 中心坐标 (像素)
                                # w, h: 宽度和高度 (像素)
    }
```

### 示例
```python
for images, batch_targets in train_loader:
    print(f"Images: {images.shape}")  # torch.Size([32, 3, 416, 416])
    
    # 访问第一个样本的第一个目标
    first_sample_targets = batch_targets[0]
    if first_sample_targets:
        first_target = first_sample_targets[0]
        print(f"Class: {first_target['class']}")
        print(f"BBox: {first_target['bbox']}")  # [cx, cy, w, h]
```

---

## 数据增强

### 可用的增强操作

#### 基础增强
- `RandomHFlip(p=0.5)` - 随机水平翻转
- `RandomVFlip(p=0.5)` - 随机竖直翻转
- `RandomScale(scale_range=(0.8, 1.2))` - 随机缩放
- `RandomRotation(angle_range=(-15, 15))` - 随机旋转
- `RandomBrightness(delta=32)` - 随机亮度调整
- `RandomContrast(factor=(0.5, 1.5))` - 随机对比度调整
- `RandomHueSaturation(hue_delta=18, sat_delta=0.5)` - 随机色调/饱和度

#### 高级增强
- `Mosaic` - YOLOv4 启发的 Mosaic 增强 (4 张图合成 1 张)
- `MixUp(alpha=1.0)` - 两张图的加权平均

#### 后处理
- `Resize(size=416, keep_ratio=True)` - 保持宽高比的缩放 + 填充
- `Normalize(mean, std)` - ImageNet 标准化
- `ToTensor()` - NumPy 到 PyTorch 的转换

### 预定义增强管道

```python
from data.augmentation import get_augmentation

# 训练增强 (强增强)
train_augment = get_augmentation('train')

# 验证增强 (仅 Resize + Normalize)
val_augment = get_augmentation('val')

# 测试增强 (仅 Resize + Normalize)
test_augment = get_augmentation('test')
```

### 自定义增强管道

```python
from data.augmentation import Compose, RandomHFlip, RandomScale, Resize, Normalize, ToTensor

# 创建自定义增强
custom_augment = Compose([
    RandomHFlip(p=0.5),
    RandomScale(scale_range=(0.8, 1.3)),
    RandomBrightness(delta=50),
    Resize(size=416, keep_ratio=True),
    Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    ),
    ToTensor()
])

# 在数据集中手动使用增强
image = cv2.imread('image.jpg')  # HWC 格式
targets = [{'class': 0, 'bbox': [100, 100, 50, 50]}]
image, targets = custom_augment(image, targets)
```

---

## DataLoader 工厂类

### 基础用法

```python
from data.dataloader import DataLoaderFactory

# 创建训练 DataLoader
train_loader = DataLoaderFactory.create_train_dataloader(
    dataset,
    batch_size=32,
    num_workers=4
)

# 创建验证 DataLoader
val_loader = DataLoaderFactory.create_val_dataloader(
    dataset,
    batch_size=32,
    num_workers=4
)

# 创建测试 DataLoader
test_loader = DataLoaderFactory.create_test_dataloader(
    dataset,
    batch_size=1,
    num_workers=0
)
```

### DataLoader 差异

| 类型 | 批大小 | Shuffle | drop_last | num_workers |
|-----|--------|---------|-----------|-------------|
| 训练 | 自定义 | True | True | 多 |
| 验证 | 自定义 | False | False | 多 |
| 测试 | 1 | False | False | 0 |

### 自定义 DataLoader

```python
from data.dataloader import DataLoaderFactory

# 高度自定义的 DataLoader
custom_loader = DataLoaderFactory.create_dataloader(
    dataset,
    batch_size=16,
    num_workers=2,
    shuffle=True,
    drop_last=False,
    pin_memory=False,
    collate_fn_type='default'  # 'default' 或 'mosaic'
)
```

---

## 自定义 collate_fn

### collate_fn_with_padding

处理可变长度边界框的标准 collate_fn。

```python
from data.dataloader import collate_fn_with_padding

# 自动处理可变大小的图像并填充到最大大小
images, batch_targets = collate_fn_with_padding(batch)
```

特点：
- ✓ 处理不同大小的图像
- ✓ 自动填充到相同大小
- ✓ 正确处理边界框坐标
- ✓ 返回规范化的张量 (float32, [0, 1] 或 ImageNet 标准化)

### collate_fn_mosaic

在批处理级别创建 2x2 Mosaic。

```python
from data.dataloader import collate_fn_mosaic

# 创建使用 Mosaic collate_fn 的 DataLoader
loader = DataLoaderFactory.create_dataloader(
    dataset,
    batch_size=4,  # 必须是 4 的倍数
    collate_fn_type='mosaic'
)
```

---

## 完整训练循环示例

```python
import torch
from data.datasets import DummyDataset
from data.dataloader import DataLoaderFactory
from models.backbone.resnet import build_backbone
from models.neck.sppf import build_neck
from models.head.decoupled_head import build_head

# 1. 创建数据集和 DataLoader
train_dataset = DummyDataset(num_samples=1000, image_size=(416, 416))
train_loader = DataLoaderFactory.create_train_dataloader(
    train_dataset,
    batch_size=32,
    num_workers=4
)

# 2. 创建模型
backbone = build_backbone(arch='resnet50', pretrained=True)
neck = build_neck(in_channels=2048, out_channels=512)
head = build_head(in_channels=512, num_classes=80, num_anchors=3)

# 3. 创建优化器
optimizer = torch.optim.SGD(
    list(backbone.parameters()) + list(neck.parameters()) + list(head.parameters()),
    lr=0.01,
    momentum=0.937,
    weight_decay=5e-4
)

# 4. 训练循环
for epoch in range(100):
    for batch_idx, (images, batch_targets) in enumerate(train_loader):
        # 前向传播
        features = backbone(images)
        features = neck(features)
        predictions = head(features)
        
        # 计算损失等...
        # loss.backward()
        # optimizer.step()
        
        if batch_idx % 10 == 0:
            print(f"Epoch {epoch}, Batch {batch_idx}, Images shape: {images.shape}")
```

---

## 性能提示

### CPU 相关
- 在 Windows 上，`num_workers` 应设置为 **0**（多进程有问题）
- 在 Linux 上，使用 `num_workers=4` 或更多
- 使用 `pin_memory=True` 以加快 CPU 到 GPU 的转移

### 内存相关
- 减少 `batch_size` 以降低内存使用
- 使用 `drop_last=True` 以避免小的最后批次
- 确保数据增强中的 Mosaic 操作不会过度增加内存

### 数据加载相关
- 使用虚拟数据集 `DummyDataset` 进行快速原型设计
- 预处理数据（裁剪、调整大小）以加快加载
- 考虑使用数据缓存或预加载

---

## 故障排除

### 问题：ImportError: No module named 'cv2'
**解决方案**：安装 OpenCV
```bash
pip install opencv-python
```

### 问题：CUDA out of memory
**解决方案**：减少 batch_size 或 image_size
```python
loader = DataLoaderFactory.create_train_dataloader(
    dataset,
    batch_size=16,  # 从 32 减少到 16
    num_workers=4
)
```

### 问题：Windows 上数据加载缓慢
**解决方案**：设置 `num_workers=0`
```python
loader = DataLoaderFactory.create_train_dataloader(
    dataset,
    batch_size=32,
    num_workers=0  # Windows 推荐
)
```

### 问题：边界框坐标不正确
**解决方案**：确保使用中心格式 (cx, cy, w, h)
```python
# 正确的格式
target = {
    'class': 0,
    'bbox': [cx, cy, w, h]  # 中心, 宽, 高
}

# 错误的格式 (角坐标)
# target = {
#     'class': 0,
#     'bbox': [x1, y1, x2, y2]  # 不要使用这个！
# }
```

---

## 参考

- [PASCAL VOC 格式](http://host.robots.ox.ac.uk/pascal/VOC/)
- [MS COCO 格式](https://cocodataset.org/)
- [PyTorch Dataset 文档](https://pytorch.org/docs/stable/data.html)
- [数据增强最佳实践](https://arxiv.org/abs/1906.06423)

---

## 下一步

查看其他文档：
- [`ARCHITECTURE.md`](ARCHITECTURE.md) - 系统架构概述
- [`API.md`](API.md) - 完整 API 参考
- [`CONFIG.md`](CONFIG.md) - 配置系统
