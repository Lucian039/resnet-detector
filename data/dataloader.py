"""
自定義 DataLoader 和 collate_fn
用於處理變數長度的邊界框批次
"""
import numpy as np
import cv2
import torch
from typing import List, Tuple, Dict, Optional
from torch.utils.data import DataLoader, Dataset


def collate_fn_with_padding(batch: List[Tuple[np.ndarray, List[Dict]]]) -> Tuple[torch.Tensor, List[List[Dict]]]:
    """
    自定義 collate_fn 处理变长邊界框
    
    Args:
        batch: 批次数据，每个元素为 (image, targets)
        
    Returns:
        images: 堆叠的图像张量 [B, 3, H, W]
        batch_targets: 目标列表列表 [[targets1], [targets2], ...]
    """
    images = []
    batch_targets = []
    
    for image, targets in batch:
        # 确保图像是 numpy array
        if isinstance(image, np.ndarray):
            # 转换为 PyTorch 张量（CHW 格式）
            if image.dtype == np.uint8:
                image = image.astype(np.float32) / 255.0
            
            # OpenCV 返回 HWC，需要转换为 CHW
            if len(image.shape) == 3:
                image = np.transpose(image, (2, 0, 1))
            
            image = torch.from_numpy(image)
        
        images.append(image)
        batch_targets.append(targets)
    
    # 堆叠图像（假设增强后大小相同）
    try:
        images = torch.stack(images, dim=0)
    except RuntimeError:
        # 如果大小不同，需要填充到相同大小
        images = _stack_images_with_padding(images)
    
    return images, batch_targets


def _stack_images_with_padding(images: List[torch.Tensor]) -> torch.Tensor:
    """
    使用填充将不同大小的图像堆叠为张量
    
    Args:
        images: 图像张量列表
        
    Returns:
        填充后的图像张量
    """
    # 找到最大尺寸
    max_h = max(img.shape[1] for img in images)
    max_w = max(img.shape[2] for img in images)
    
    batch_size = len(images)
    channels = images[0].shape[0]
    
    # 创建填充张量
    padded_images = torch.zeros(batch_size, channels, max_h, max_w, dtype=images[0].dtype)
    
    for i, img in enumerate(images):
        h, w = img.shape[1], img.shape[2]
        padded_images[i, :, :h, :w] = img
    
    return padded_images


def collate_fn_mosaic(batch: List[Tuple[np.ndarray, List[Dict]]]) -> Tuple[torch.Tensor, List[List[Dict]]]:
    """
    Mosaic collate_fn - 在批处理级别创建 2x2 mosaic
    
    Args:
        batch: 批次数据
        
    Returns:
        mosaic_images: Mosaic 后的图像张量
        batch_targets: 对应的目标列表
    """
    if len(batch) < 4:
        # 如果少于 4 个样本，使用标准 collate_fn
        return collate_fn_with_padding(batch)
    
    # 分组为 2x2 mosaic
    mosaic_count = len(batch) // 4
    mosaic_images = []
    batch_targets = []
    
    for mosaic_idx in range(mosaic_count):
        start_idx = mosaic_idx * 4
        mosaic_batch = batch[start_idx:start_idx + 4]
        
        # 创建 2x2 mosaic
        mosaic_img, mosaic_tgt = _create_mosaic_2x2(mosaic_batch)
        mosaic_images.append(mosaic_img)
        batch_targets.extend(mosaic_tgt)
    
    # 处理剩余的样本
    remaining = len(batch) % 4
    if remaining > 0:
        remaining_batch = batch[-remaining:]
        remaining_images, remaining_targets = collate_fn_with_padding(remaining_batch)
        mosaic_images.append(remaining_images[0] if remaining == 1 else remaining_images)
        batch_targets.extend(remaining_targets)
    
    # 堆叠所有 mosaic 图像
    mosaic_images = torch.stack([img if isinstance(img, torch.Tensor) else torch.from_numpy(img) 
                                 for img in mosaic_images], dim=0)
    
    return mosaic_images, batch_targets


def _create_mosaic_2x2(batch_4: List[Tuple[np.ndarray, List[Dict]]]) -> Tuple[torch.Tensor, List[List[Dict]]]:
    """
    创建 2x2 mosaic 图像
    
    Args:
        batch_4: 4 个样本的列表
        
    Returns:
        mosaic 图像和对应的目标
    """
    images = []
    all_targets = []
    
    # 获取图像大小
    h, w = batch_4[0][0].shape[:2]
    mosaic_h, mosaic_w = h * 2, w * 2
    
    # 初始化 mosaic 背景
    mosaic = np.zeros((mosaic_h, mosaic_w, 3), dtype=np.uint8)
    
    # 位置信息
    positions = [(0, 0), (w, 0), (0, h), (w, h)]
    
    for idx, (image, targets) in enumerate(batch_4):
        x_offset, y_offset = positions[idx]
        
        # 调整图像大小（如果需要）
        if image.shape[:2] != (h, w):
            image = cv2.resize(image, (w, h))
        
        # 放置在 mosaic 中
        mosaic[y_offset:y_offset + h, x_offset:x_offset + w] = image
        
        # 调整目标坐标
        adjusted_targets = []
        for target in targets:
            bbox = target['bbox'].copy()  # [cx, cy, w, h]
            
            # 调整中心坐标
            bbox[0] += x_offset
            bbox[1] += y_offset
            
            adjusted_target = target.copy()
            adjusted_target['bbox'] = bbox
            adjusted_targets.append(adjusted_target)
        
        all_targets.append(adjusted_targets)
    
    # 转换为 tensor
    mosaic = _numpy_to_tensor(mosaic)
    
    return mosaic, all_targets


def _numpy_to_tensor(image: np.ndarray) -> torch.Tensor:
    """
    将 numpy 图像转换为 PyTorch 张量
    
    Args:
        image: HWC 格式的 numpy 数组
        
    Returns:
        CHW 格式的 PyTorch 张量
    """
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    
    # HWC -> CHW
    if len(image.shape) == 3:
        image = np.transpose(image, (2, 0, 1))
    
    return torch.from_numpy(image)


class DataLoaderFactory:
    """
    DataLoader 工厂类 - 提供统一接口创建 DataLoader
    """
    
    @staticmethod
    def create_dataloader(
        dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 4,
        shuffle: bool = True,
        drop_last: bool = True,
        pin_memory: bool = True,
        collate_fn_type: str = 'default',
        **kwargs
    ) -> DataLoader:
        """
        创建 DataLoader
        
        Args:
            dataset: PyTorch Dataset 实例
            batch_size: 批大小
            num_workers: 数据加载工作进程数
            shuffle: 是否打乱数据
            drop_last: 是否丢弃最后不完整的批次
            pin_memory: 是否锁定内存（加快 GPU 传输）
            collate_fn_type: collate_fn 类型 ('default', 'mosaic', 'custom')
            **kwargs: 传递给 DataLoader 的其他参数
            
        Returns:
            DataLoader 实例
        """
        # 选择 collate_fn
        collate_fn_dict = {
            'default': collate_fn_with_padding,
            'mosaic': collate_fn_mosaic,
        }
        
        collate_fn = collate_fn_dict.get(collate_fn_type, collate_fn_with_padding)
        
        dataloader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=shuffle,
            drop_last=drop_last,
            pin_memory=pin_memory,
            collate_fn=collate_fn,
            **kwargs
        )
        
        return dataloader
    
    @staticmethod
    def create_train_dataloader(
        dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 4,
        **kwargs
    ) -> DataLoader:
        """创建训练 DataLoader"""
        return DataLoaderFactory.create_dataloader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=True,
            drop_last=True,
            pin_memory=True,
            **kwargs
        )
    
    @staticmethod
    def create_val_dataloader(
        dataset: Dataset,
        batch_size: int = 32,
        num_workers: int = 4,
        **kwargs
    ) -> DataLoader:
        """创建验证 DataLoader"""
        return DataLoaderFactory.create_dataloader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=True,
            **kwargs
        )
    
    @staticmethod
    def create_test_dataloader(
        dataset: Dataset,
        batch_size: int = 1,
        num_workers: int = 0,
        **kwargs
    ) -> DataLoader:
        """创建测试 DataLoader"""
        return DataLoaderFactory.create_dataloader(
            dataset,
            batch_size=batch_size,
            num_workers=num_workers,
            shuffle=False,
            drop_last=False,
            pin_memory=False,
            **kwargs
        )


# 用于导入
__all__ = [
    'collate_fn_with_padding',
    'collate_fn_mosaic',
    'DataLoaderFactory',
]
