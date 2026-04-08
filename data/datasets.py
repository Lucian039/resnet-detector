"""
數據集類別
支持 PASCAL VOC 和 MS COCO 格式的標註檔案
"""
import os
import json
import xml.etree.ElementTree as ET
import numpy as np
import cv2
from typing import List, Dict, Tuple, Optional
from torch.utils.data import Dataset
from .augmentation import get_augmentation, Compose


class VOCDataset(Dataset):
    """
    PASCAL VOC 格式數據集
    
    目錄結構：
    VOC2012/
    ├── JPEGImages/          # 圖像文件
    ├── Annotations/         # XML 標註文件
    └── ImageSets/Main/
        ├── train.txt
        ├── val.txt
        └── test.txt
    """
    
    def __init__(self,
                 data_dir: str,
                 data_split: str = 'train',
                 year: str = '2012',
                 augment_type: str = 'train',
                 class_names: Optional[List[str]] = None):
        """
        初始化 VOC 數據集
        
        Args:
            data_dir: 數據集根目錄
            data_split: 數據集分割 ('train', 'val', 'test')
            year: VOC 版本 ('2007', '2012')
            augment_type: 增強類型 ('train', 'val', 'test')
            class_names: 類別名稱列表
        """
        self.data_dir = data_dir
        self.data_split = data_split
        self.year = year
        self.augment = get_augmentation(augment_type)
        
        # PASCAL VOC 默認類別
        if class_names is None:
            self.class_names = [
                'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
                'bus', 'car', 'cat', 'chair', 'cow',
                'diningtable', 'dog', 'horse', 'motorbike', 'person',
                'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
            ]
        else:
            self.class_names = class_names
        
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # 獲取圖像列表
        self.image_ids = self._load_image_ids()
        self.image_dir = os.path.join(data_dir, 'JPEGImages')
        self.annotation_dir = os.path.join(data_dir, 'Annotations')
    
    def _load_image_ids(self) -> List[str]:
        """加載圖像 ID 列表"""
        split_file = os.path.join(
            self.data_dir, 'ImageSets', 'Main', 
            f'{self.data_split}.txt'
        )
        
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"Not found: {split_file}")
        
        with open(split_file, 'r') as f:
            image_ids = [line.strip() for line in f if line.strip()]
        
        return image_ids
    
    def _parse_annotation(self, annotation_file: str) -> List[Dict]:
        """
        解析 XML 標註文件
        
        Returns:
            List[Dict]: 邊界框列表，每個包含 'bbox', 'class', 'name'
        """
        tree = ET.parse(annotation_file)
        root = tree.getroot()
        
        targets = []
        
        for obj in root.findall('object'):
            class_name = obj.find('name').text
            
            # 跳過困難的物體
            difficult = obj.find('difficult')
            if difficult is not None and int(difficult.text) == 1:
                continue
            
            if class_name not in self.class_to_idx:
                continue
            
            class_idx = self.class_to_idx[class_name]
            
            # 獲取邊界框（x1, y1, x2, y2）
            bbox_elem = obj.find('bndbox')
            x1 = float(bbox_elem.find('xmin').text)
            y1 = float(bbox_elem.find('ymin').text)
            x2 = float(bbox_elem.find('xmax').text)
            y2 = float(bbox_elem.find('ymax').text)
            
            # 轉換為中心格式 (cx, cy, w, h)
            cx = (x1 + x2) / 2
            cy = (y1 + y2) / 2
            w = x2 - x1
            h = y2 - y1
            
            targets.append({
                'class': class_idx,
                'class_name': class_name,
                'bbox': [cx, cy, w, h]  # 中心格式
            })
        
        return targets
    
    def __len__(self) -> int:
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, List[Dict]]:
        image_id = self.image_ids[idx]
        
        # 加載圖像
        image_file = os.path.join(self.image_dir, f'{image_id}.jpg')
        image = cv2.imread(image_file)
        
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_file}")
        
        # 加載標註
        annotation_file = os.path.join(self.annotation_dir, f'{image_id}.xml')
        targets = self._parse_annotation(annotation_file)
        
        # 應用增強
        image, targets = self.augment(image, targets)
        
        return image, targets


class COCODataset(Dataset):
    """
    MS COCO 格式數據集
    
    目錄結構：
    COCO/
    ├── train2017/              # 訓練圖像
    ├── val2017/                # 驗證圖像
    ├── annotations/
    │   ├── instances_train2017.json
    │   └── instances_val2017.json
    """
    
    def __init__(self,
                 data_dir: str,
                 data_split: str = 'train',
                 year: str = '2017',
                 augment_type: str = 'train',
                 class_names: Optional[List[str]] = None):
        """
        初始化 COCO 數據集
        
        Args:
            data_dir: 數據集根目錄
            data_split: 數據集分割 ('train', 'val')
            year: COCO 版本 ('2017', '2014')
            augment_type: 增強類型 ('train', 'val', 'test')
            class_names: 類別名稱列表
        """
        self.data_dir = data_dir
        self.data_split = data_split
        self.year = year
        self.augment = get_augmentation(augment_type)
        
        # COCO 類別（簡化，只列出部分）
        if class_names is None:
            self.class_names = [
                'person', 'bicycle', 'car', 'motorcycle', 'airplane',
                'bus', 'train', 'truck', 'boat', 'traffic light',
                'fire hydrant', 'stop sign', 'parking meter', 'bench', 'cat',
                'dog', 'horse', 'sheep', 'cow', 'elephant',
                'bear', 'zebra', 'giraffe', 'backpack', 'umbrella'
                # ... 總計 80 個類別
            ]
        else:
            self.class_names = class_names
        
        self.class_to_idx = {name: idx for idx, name in enumerate(self.class_names)}
        
        # 加載 COCO 標註
        self._load_coco_annotations()
        
        self.image_dir = os.path.join(
            data_dir, 
            f'{data_split}{year}' if data_split == 'train' else f'{data_split}{year}'
        )
    
    def _load_coco_annotations(self):
        """加載 COCO JSON 標註"""
        annotation_file = os.path.join(
            self.data_dir,
            'annotations',
            f'instances_{self.data_split}{self.year}.json'
        )
        
        if not os.path.exists(annotation_file):
            raise FileNotFoundError(f"Annotation file not found: {annotation_file}")
        
        with open(annotation_file, 'r') as f:
            coco_data = json.load(f)
        
        # 構建圖像 ID 到標註的映射
        self.image_info = {}
        for img_info in coco_data['images']:
            self.image_info[img_info['id']] = {
                'file_name': img_info['file_name'],
                'width': img_info['width'],
                'height': img_info['height'],
                'annotations': []
            }
        
        # 構建類別 ID 映射
        self.coco_class_to_idx = {}
        for cat in coco_data['categories']:
            if cat['name'] in self.class_to_idx:
                self.coco_class_to_idx[cat['id']] = self.class_to_idx[cat['name']]
        
        # 添加標註
        for anno in coco_data['annotations']:
            img_id = anno['image_id']
            if img_id in self.image_info and anno['category_id'] in self.coco_class_to_idx:
                self.image_info[img_id]['annotations'].append(anno)
        
        # 獲取圖像 ID 列表
        self.image_ids = list(self.image_info.keys())
    
    def __len__(self) -> int:
        return len(self.image_ids)
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, List[Dict]]:
        image_id = self.image_ids[idx]
        img_info = self.image_info[image_id]
        
        # 加載圖像
        image_file = os.path.join(self.image_dir, img_info['file_name'])
        image = cv2.imread(image_file)
        
        if image is None:
            raise FileNotFoundError(f"Image not found: {image_file}")
        
        # 解析標註
        targets = []
        for anno in img_info['annotations']:
            bbox = anno['bbox']  # [x, y, w, h]
            
            # 轉換為中心格式
            cx = bbox[0] + bbox[2] / 2
            cy = bbox[1] + bbox[3] / 2
            w = bbox[2]
            h = bbox[3]
            
            class_idx = self.coco_class_to_idx[anno['category_id']]
            
            targets.append({
                'class': class_idx,
                'class_name': self.class_names[class_idx],
                'bbox': [cx, cy, w, h]
            })
        
        # 應用增強
        image, targets = self.augment(image, targets)
        
        return image, targets


class DummyDataset(Dataset):
    """
    虛擬數據集 - 用於測試和開發
    生成隨機圖像和邊界框
    """
    
    def __init__(self, num_samples: int = 10, 
                 image_size: Tuple[int, int] = (416, 416),
                 num_objects_per_image: int = 3,
                 num_classes: int = 80):
        """
        初始化虛擬數據集
        
        Args:
            num_samples: 樣本數
            image_size: 圖像大小
            num_objects_per_image: 每張圖像的平均物體數
            num_classes: 類別數
        """
        self.num_samples = num_samples
        self.image_size = image_size
        self.num_objects_per_image = num_objects_per_image
        self.num_classes = num_classes
        self.augment = get_augmentation('train')
    
    def __len__(self) -> int:
        return self.num_samples
    
    def __getitem__(self, idx: int) -> Tuple[np.ndarray, List[Dict]]:
        # 生成隨機圖像
        image = np.random.randint(0, 255, (*self.image_size, 3), dtype=np.uint8)
        
        # 生成隨機邊界框
        num_objects = np.random.randint(1, self.num_objects_per_image + 1)
        targets = []
        
        for _ in range(num_objects):
            # 隨機邊界框（中心格式）
            cx = np.random.uniform(50, self.image_size[1] - 50)
            cy = np.random.uniform(50, self.image_size[0] - 50)
            w = np.random.uniform(20, 100)
            h = np.random.uniform(20, 100)
            
            class_idx = np.random.randint(0, self.num_classes)
            
            targets.append({
                'class': class_idx,
                'class_name': f'class_{class_idx}',
                'bbox': [cx, cy, w, h]
            })
        
        # 應用增強
        image, targets = self.augment(image, targets)
        
        return image, targets
