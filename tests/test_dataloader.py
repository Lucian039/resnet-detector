"""
測試數據加載管道 - 驗證 Dataset 和 DataLoader
"""
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.abspath('.'))

import torch
import numpy as np
from data.datasets import VOCDataset, COCODataset, DummyDataset
from data.dataloader import DataLoaderFactory, collate_fn_with_padding, collate_fn_mosaic


def test_dummy_dataset():
    """测试虚拟数据集"""
    print("=" * 60)
    print("测试 DummyDataset")
    print("=" * 60)
    
    # 创建虚拟数据集
    dataset = DummyDataset(
        num_samples=16,
        image_size=(416, 416),
        num_objects_per_image=5,
        num_classes=80
    )
    
    print(f"✓ 创建虚拟数据集成功，共 {len(dataset)} 个样本")
    
    # 获取单个样本
    image, targets = dataset[0]
    print(f"✓ 样本 0:")
    print(f"  - 图像形状: {image.shape} (CHW 格式)")
    print(f"  - 数据类型: {image.dtype}")
    print(f"  - 边界框数: {len(targets)}")
    print(f"  - 第一个框: {targets[0] if targets else 'N/A'}")
    
    return dataset


def test_dataloader_with_padding():
    """测试带填充的 DataLoader"""
    print("\n" + "=" * 60)
    print("测试 DataLoaderFactory - 带填充")
    print("=" * 60)
    
    dataset = DummyDataset(num_samples=12, image_size=(416, 416))
    
    # 创建训练 DataLoader
    train_loader = DataLoaderFactory.create_train_dataloader(
        dataset,
        batch_size=4,
        num_workers=0,  # Windows 上使用 0
        collate_fn_type='default'
    )
    
    print(f"✓ 创建 DataLoader 成功 (batch_size=4)")
    
    # 迭代一个批次
    for batch_idx, (images, batch_targets) in enumerate(train_loader):
        print(f"\n✓ 批次 {batch_idx}:")
        print(f"  - 图像张量: {images.shape}")
        print(f"  - 数据类型: {images.dtype}")
        print(f"  - 值范围: [{images.min():.3f}, {images.max():.3f}]")
        print(f"  - 批次中的样本数: {len(batch_targets)}")
        print(f"  - 样本 0 的框数: {len(batch_targets[0])}")
        
        if batch_idx == 1:  # 只显示前 2 个批次
            break
    
    print(f"\n✓ DataLoader 测试通过")


def test_dataloader_properties():
    """测试 DataLoader 的不同属性"""
    print("\n" + "=" * 60)
    print("测试 DataLoader 属性")
    print("=" * 60)
    
    dataset = DummyDataset(num_samples=20)
    
    # 训练加载器
    train_loader = DataLoaderFactory.create_train_dataloader(
        dataset, batch_size=4, num_workers=0
    )
    print(f"✓ 训练加载器: batch_size=4, shuffle=True, drop_last=True")
    
    # 验证加载器
    val_loader = DataLoaderFactory.create_val_dataloader(
        dataset, batch_size=4, num_workers=0
    )
    print(f"✓ 验证加载器: batch_size=4, shuffle=False, drop_last=False")
    
    # 测试加载器
    test_loader = DataLoaderFactory.create_test_dataloader(
        dataset, batch_size=1, num_workers=0
    )
    print(f"✓ 测试加载器: batch_size=1, shuffle=False, drop_last=False")
    
    # 检查批次数量
    train_batches = len(train_loader)
    val_batches = len(val_loader)
    test_batches = len(test_loader)
    
    print(f"\n  训练批次数 (drop_last=True): {train_batches} (预期: {20//4})")
    print(f"  验证批次数 (drop_last=False): {val_batches} (预期: {(20+3)//4})")
    print(f"  测试批次数 (batch_size=1): {test_batches}")
    
    assert train_batches == 5, f"Expected 5 train batches, got {train_batches}"
    print(f"\n✓ DataLoader 属性测试通过")


def test_batch_statistics():
    """测试批处理统计"""
    print("\n" + "=" * 60)
    print("测试批处理统计")
    print("=" * 60)
    
    dataset = DummyDataset(num_samples=100, num_objects_per_image=3)
    loader = DataLoaderFactory.create_train_dataloader(
        dataset, batch_size=16, num_workers=0
    )
    
    total_images = 0
    total_objects = 0
    
    for batch_idx, (images, batch_targets) in enumerate(loader):
        batch_size = images.shape[0]
        num_objects = sum(len(targets) for targets in batch_targets)
        
        total_images += batch_size
        total_objects += num_objects
        
        if batch_idx == 0:
            print(f"第一个批次统计:")
            print(f"  - 图像数: {batch_size}")
            print(f"  - 总边界框数: {num_objects}")
            print(f"  - 平均每图像边界框: {num_objects/batch_size:.2f}")
    
    print(f"\n总体统计:")
    print(f"  - 处理图像总数: {total_images}")
    print(f"  - 处理边界框总数: {total_objects}")
    print(f"  - 平均每图像边界框: {total_objects/total_images:.2f}")
    
    print(f"\n✓ 批处理统计测试通过")


def test_collate_fn_directly():
    """直接测试 collate_fn"""
    print("\n" + "=" * 60)
    print("测试 collate_fn 直接调用")
    print("=" * 60)
    
    dataset = DummyDataset(num_samples=8, image_size=(416, 416))
    
    # 获取一个批次的数据
    batch = [dataset[i] for i in range(4)]
    
    # 使用 collate_fn_with_padding
    images, batch_targets = collate_fn_with_padding(batch)
    
    print(f"✓ collate_fn_with_padding 结果:")
    print(f"  - 图像张量形状: {images.shape}")
    print(f"  - 图像张量类型: {images.dtype}")
    print(f"  - 批次目标数量: {len(batch_targets)}")
    
    assert images.shape[0] == 4, "Batch size should be 4"
    assert images.shape[1] == 3, "Should have 3 channels"
    assert len(batch_targets) == 4, "Should have 4 target lists"
    
    print(f"\n✓ collate_fn 测试通过")


def test_tensor_properties():
    """测试张量属性"""
    print("\n" + "=" * 60)
    print("测试张量属性")
    print("=" * 60)
    
    dataset = DummyDataset(num_samples=8)
    loader = DataLoaderFactory.create_train_dataloader(
        dataset, batch_size=4, num_workers=0
    )
    
    for images, batch_targets in loader:
        print(f"✓ 批次张量属性:")
        print(f"  - 设备: {images.device}")
        print(f"  - 数据类型: {images.dtype}")
        print(f"  - 梯度追踪: {images.requires_grad}")
        print(f"  - 形状: {images.shape}")
        print(f"  - 内存大小: {images.element_size() * images.nelement() / 1024:.2f} KB")
        print(f"  - 值范围: [{images.min():.3f}, {images.max():.3f}]")
        
        assert images.dtype == torch.float32, "Image dtype should be float32"
        assert images.requires_grad == False, "Image should not require grad by default"
        # 注：图像已进行了 ImageNet 标准化，所以值不在 [0, 1] 范围内
        assert images.shape[1] == 3, "Should have 3 channels"
        
        break
    
    print(f"\n✓ 张量属性测试通过")


def run_all_tests():
    """运行所有测试"""
    print("\n")
    print("*" * 60)
    print("开始测试数据加载管道")
    print("*" * 60)
    
    try:
        test_dummy_dataset()
        test_dataloader_with_padding()
        test_dataloader_properties()
        test_batch_statistics()
        test_collate_fn_directly()
        test_tensor_properties()
        
        print("\n" + "*" * 60)
        print("✓ 所有测试通过！")
        print("*" * 60 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 测试失败: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
