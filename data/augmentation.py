"""
數據增強模塊
包含基礎和進階的圖像處理和增強技術
"""
import cv2
import numpy as np
import torch
import random
from typing import Tuple, List, Optional


class Compose:
    """組合多個增強操作"""
    
    def __init__(self, transforms: List):
        self.transforms = transforms
    
    def __call__(self, image, targets=None):
        for t in self.transforms:
            image, targets = t(image, targets)
        return image, targets


class RandomHFlip:
    """隨機水平翻轉"""
    
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, targets=None):
        if random.random() < self.prob:
            image = cv2.flip(image, 1)  # 1 表示水平翻轉
            if targets is not None:
                h, w = image.shape[:2]
                for target in targets:
                    # 翻轉邊界框 (cx, cy, w, h) 格式下，cx = w - cx
                    cx = target['bbox'][0]
                    target['bbox'][0] = w - cx
        return image, targets


class RandomVFlip:
    """隨機垂直翻轉"""
    
    def __init__(self, prob=0.5):
        self.prob = prob
    
    def __call__(self, image, targets=None):
        if random.random() < self.prob:
            image = cv2.flip(image, 0)  # 0 表示垂直翻轉
            if targets is not None:
                h, w = image.shape[:2]
                for target in targets:
                    cy = target['bbox'][1]
                    target['bbox'][1] = h - cy
        return image, targets


class RandomScale:
    """隨機縮放"""
    
    def __init__(self, scale_range: Tuple[float, float] = (0.8, 1.2)):
        """
        Args:
            scale_range: (min_scale, max_scale) 縮放範圍
        """
        self.scale_range = scale_range
    
    def __call__(self, image, targets=None):
        scale = random.uniform(*self.scale_range)
        h, w = image.shape[:2]
        new_h, new_w = int(h * scale), int(w * scale)
        
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        if targets is not None:
            for target in targets:
                # 縮放邊界框
                target['bbox'][0] *= scale
                target['bbox'][1] *= scale
                target['bbox'][2] *= scale
                target['bbox'][3] *= scale
        
        return image, targets


class RandomRotation:
    """隨機旋轉"""
    
    def __init__(self, angles: Tuple[float, float] = (-15, 15)):
        """
        Args:
            angles: (min_angle, max_angle) 旋轉角度範圍（度數）
        """
        self.angles = angles
    
    def __call__(self, image, targets=None):
        angle = random.uniform(*self.angles)
        h, w = image.shape[:2]
        
        # 獲取旋轉矩陣
        center = (w // 2, h // 2)
        rot_matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
        
        # 旋轉圖像
        image = cv2.warpAffine(image, rot_matrix, (w, h))
        
        # 注：簡化實現，不旋轉邊界框
        # 真實應用中需要旋轉四個角點然後計算新的邊界框
        
        return image, targets


class RandomBrightness:
    """隨機調整亮度"""
    
    def __init__(self, brightness_delta: float = 32):
        """
        Args:
            brightness_delta: 亮度變化範圍 [0, delta]
        """
        self.brightness_delta = brightness_delta
    
    def __call__(self, image, targets=None):
        if random.random() < 0.5:
            delta = random.uniform(-self.brightness_delta, self.brightness_delta)
            image = cv2.convertScaleAbs(image, alpha=1, beta=delta)
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image, targets


class RandomContrast:
    """隨機調整對比度"""
    
    def __init__(self, lower: float = 0.5, upper: float = 1.5):
        self.lower = lower
        self.upper = upper
    
    def __call__(self, image, targets=None):
        if random.random() < 0.5:
            alpha = random.uniform(self.lower, self.upper)
            image = cv2.convertScaleAbs(image, alpha=alpha, beta=0)
            image = np.clip(image, 0, 255).astype(np.uint8)
        return image, targets


class RandomHueSaturation:
    """隨機調整色調和飽和度"""
    
    def __init__(self, hue_delta: int = 18, saturation_delta: int = 32):
        self.hue_delta = hue_delta
        self.saturation_delta = saturation_delta
    
    def __call__(self, image, targets=None):
        # 轉換到 HSV 色彩空間
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV).astype(np.float32)
        
        if random.random() < 0.5:
            hue_shift = random.randint(-self.hue_delta, self.hue_delta)
            hsv[:, :, 0] = (hsv[:, :, 0] + hue_shift) % 180
        
        if random.random() < 0.5:
            sat_shift = random.randint(-self.saturation_delta, self.saturation_delta)
            hsv[:, :, 1] = np.clip(hsv[:, :, 1] + sat_shift, 0, 255)
        
        # 轉換回 BGR
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        image = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        return image, targets


class Mosaic:
    """
    Mosaic 增強 - 將 4 張圖像組合成一張
    
    這是 YOLOv4 引入的高級增強技術
    提高小物體檢測的性能
    """
    
    def __init__(self, mosaic_size: int = 416):
        """
        Args:
            mosaic_size: 最終馬賽克圖像的大小
        """
        self.mosaic_size = mosaic_size
    
    def __call__(self, images_and_targets: List[Tuple]):
        """
        Args:
            images_and_targets: [(image, targets), ...] 列表，應包含 4 組數據
        
        Returns:
            mosaic_image: 組合後的馬賽克圖像
            combined_targets: 合併的所有目標
        """
        if len(images_and_targets) < 4:
            # 數據不足，返回第一張
            return images_and_targets[0]
        
        # 隨機選擇 4 張圖像
        selected = random.sample(images_and_targets, 4)
        
        # 創建馬賽克畫布
        mosaic = np.zeros((self.mosaic_size * 2, self.mosaic_size * 2, 3), dtype=np.uint8)
        
        # 4 張圖像的位置
        positions = [
            (0, 0),                              # 左上
            (self.mosaic_size, 0),               # 右上
            (0, self.mosaic_size),               # 左下
            (self.mosaic_size, self.mosaic_size) # 右下
        ]
        
        combined_targets = []
        
        for idx, (image, targets) in enumerate(selected):
            x_offset, y_offset = positions[idx]
            
            # 調整圖像大小
            resized = cv2.resize(image, (self.mosaic_size, self.mosaic_size))
            
            # 放置到馬賽克畫布
            mosaic[y_offset:y_offset+self.mosaic_size, 
                   x_offset:x_offset+self.mosaic_size] = resized
            
            # 調整邊界框坐標
            if targets is not None:
                for target in targets:
                    new_target = target.copy()
                    # 縮放到馬賽克塊大小
                    h, w = image.shape[:2]
                    scale_h = self.mosaic_size / h
                    scale_w = self.mosaic_size / w
                    
                    cx, cy, tw, th = new_target['bbox']
                    new_target['bbox'] = [
                        cx * scale_w + x_offset,
                        cy * scale_h + y_offset,
                        tw * scale_w,
                        th * scale_h
                    ]
                    combined_targets.append(new_target)
        
        # 隨機裁剪馬賽克圖像
        final_size = self.mosaic_size
        max_x = self.mosaic_size
        max_y = self.mosaic_size
        
        x_start = random.randint(0, max_x)
        y_start = random.randint(0, max_y)
        
        mosaic = mosaic[y_start:y_start+final_size, x_start:x_start+final_size]
        
        # 調整邊界框坐標
        for target in combined_targets:
            target['bbox'][0] -= x_start
            target['bbox'][1] -= y_start
        
        # 移除超出邊界的邊界框
        valid_targets = []
        for target in combined_targets:
            cx, cy, w, h = target['bbox']
            if 0 <= cx < final_size and 0 <= cy < final_size:
                valid_targets.append(target)
        
        return mosaic, valid_targets


class MixUp:
    """
    MixUp 增強 - 將兩張圖像混合
    
    圖像：alpha * img1 + (1-alpha) * img2
    邊界框：保留兩個圖像的所有邊界框
    """
    
    def __init__(self, alpha: float = 0.5):
        self.alpha = alpha
    
    def __call__(self, image1_target1: Tuple, image2_target2: Tuple):
        """
        Args:
            image1_target1: (image1, targets1)
            image2_target2: (image2, targets2)
        
        Returns:
            mixed_image: 混合後的圖像
            combined_targets: 合併的所有目標
        """
        image1, targets1 = image1_target1
        image2, targets2 = image2_target2
        
        # 調整兩個圖像到相同大小
        height = max(image1.shape[0], image2.shape[0])
        width = max(image1.shape[1], image2.shape[1])
        
        image1 = cv2.resize(image1, (width, height))
        image2 = cv2.resize(image2, (width, height))
        
        # 混合圖像
        alpha = random.uniform(0, self.alpha * 2)  # [0, 2*alpha]
        mixed_image = cv2.addWeighted(image1, alpha, image2, 1 - alpha, 0)
        
        # 合併邊界框
        combined_targets = []
        if targets1:
            combined_targets.extend(targets1)
        if targets2:
            combined_targets.extend(targets2)
        
        return mixed_image, combined_targets


class Resize:
    """調整大小到指定尺寸"""
    
    def __init__(self, size: int):
        self.size = size
    
    def __call__(self, image, targets=None):
        h, w = image.shape[:2]
        
        # 計算縮放因子，保持長寬比
        scale = min(self.size / h, self.size / w)
        
        new_h = int(h * scale)
        new_w = int(w * scale)
        
        image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
        # 填充到指定大小
        padded = np.zeros((self.size, self.size, 3), dtype=image.dtype)
        padded[:new_h, :new_w] = image
        
        if targets is not None:
            for target in targets:
                # 縮放邊界框
                target['bbox'][0] *= scale
                target['bbox'][1] *= scale
                target['bbox'][2] *= scale
                target['bbox'][3] *= scale
        
        return padded, targets


class Normalize:
    """正規化圖像到 [0, 1] 和應用標準化"""
    
    def __init__(self, mean: List[float] = None, std: List[float] = None):
        """
        Args:
            mean: RGB 通道的平均值（如 ImageNet: [0.485, 0.456, 0.406]）
            std: RGB 通道的標準差（如 ImageNet: [0.229, 0.224, 0.225]）
        """
        self.mean = mean or [0.485, 0.456, 0.406]
        self.std = std or [0.229, 0.224, 0.225]
    
    def __call__(self, image, targets=None):
        # 轉換為浮點數並正規化到 [0, 1]
        image = image.astype(np.float32) / 255.0
        
        # BGR 轉 RGB
        image = image[:, :, ::-1]
        
        # 應用標準化
        for i in range(3):
            image[:, :, i] = (image[:, :, i] - self.mean[i]) / self.std[i]
        
        return image, targets


class ToTensor:
    """將 numpy 數組轉換為 PyTorch 張量"""
    
    def __call__(self, image, targets=None):
        # (H, W, C) -> (C, H, W)
        # 確保連續的內存布局（處理負 stride 問題）
        image = np.ascontiguousarray(image)
        image = torch.from_numpy(image).permute(2, 0, 1).float()
        return image, targets


def get_augmentation(augment_type: str = 'train') -> Compose:
    """
    獲取預定義的增強組合
    
    Args:
        augment_type: 'train', 'val', 或 'test'
    
    Returns:
        Compose 對象
    """
    if augment_type == 'train':
        transforms = [
            RandomHFlip(prob=0.5),
            RandomVFlip(prob=0.1),
            RandomScale(scale_range=(0.8, 1.2)),
            RandomBrightness(brightness_delta=32),
            RandomContrast(lower=0.5, upper=1.5),
            RandomHueSaturation(hue_delta=18, saturation_delta=32),
            Resize(416),
            Normalize(),
            ToTensor()
        ]
    elif augment_type == 'val':
        transforms = [
            Resize(416),
            Normalize(),
            ToTensor()
        ]
    else:  # test
        transforms = [
            Resize(416),
            Normalize(),
            ToTensor()
        ]
    
    return Compose(transforms)
