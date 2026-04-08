"""
評估指標模組
計算 mAP、Precision、Recall 等檢測評估指標
"""
import numpy as np
import torch
from typing import List, Dict, Tuple, Optional
from collections import defaultdict


class MetricsCalculator:
    """評估指標計算器"""
    
    def __init__(self, num_classes: int, iou_threshold: float = 0.5):
        """
        初始化評估指標計算器
        
        Args:
            num_classes: 類別數
            iou_threshold: IoU 閾值
        """
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        
        # 存儲預測和真實標籤
        self.predictions = []
        self.ground_truths = []
    
    def reset(self):
        """重置所有數據"""
        self.predictions = []
        self.ground_truths = []
    
    def add_predictions(self, 
                       predictions: Dict[str, torch.Tensor],
                       image_id: int):
        """
        添加預測結果
        
        Args:
            predictions: 字典包含 'boxes', 'scores', 'class_ids'
            image_id: 圖像 ID
        """
        if predictions['boxes'].shape[0] == 0:
            return
        
        boxes = predictions['boxes'].cpu().numpy()
        scores = predictions['scores'].cpu().numpy()
        class_ids = predictions['class_ids'].cpu().numpy()
        
        for box, score, class_id in zip(boxes, scores, class_ids):
            self.predictions.append({
                'image_id': image_id,
                'class_id': int(class_id),
                'bbox': box,  # [x1, y1, x2, y2]
                'score': float(score)
            })
    
    def add_ground_truth(self,
                        targets: List[Dict],
                        image_id: int):
        """
        添加真實標籤
        
        Args:
            targets: 目標字典列表，每個包含 'class', 'bbox'
            image_id: 圖像 ID
        """
        for target in targets:
            # 轉換中心格式到角落格式
            bbox = target['bbox']  # [cx, cy, w, h]
            cx, cy, w, h = bbox
            x1 = cx - w / 2
            y1 = cy - h / 2
            x2 = cx + w / 2
            y2 = cy + h / 2
            
            self.ground_truths.append({
                'image_id': image_id,
                'class_id': int(target['class']),
                'bbox': np.array([x1, y1, x2, y2]),
                'difficult': target.get('difficult', False),
                'used': False
            })
    
    def compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        計算兩個邊界框的 IoU
        
        Args:
            box1: [x1, y1, x2, y2]
            box2: [x1, y1, x2, y2]
            
        Returns:
            IoU 值 (0-1)
        """
        # 計算交集
        inter_xmin = max(box1[0], box2[0])
        inter_ymin = max(box1[1], box2[1])
        inter_xmax = min(box1[2], box2[2])
        inter_ymax = min(box1[3], box2[3])
        
        inter_width = max(0, inter_xmax - inter_xmin)
        inter_height = max(0, inter_ymax - inter_ymin)
        inter_area = inter_width * inter_height
        
        # 計算並集
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def compute_ap(self, class_id: int) -> Tuple[float, float, float]:
        """
        計算單個類別的 AP（Average Precision）
        
        Args:
            class_id: 類別 ID
            
        Returns:
            (AP, Precision, Recall) 元組
        """
        # 篩選該類別的預測和真實
        class_predictions = [p for p in self.predictions if p['class_id'] == class_id]
        class_gts = [g for g in self.ground_truths if g['class_id'] == class_id]
        
        if len(class_gts) == 0:
            return 0.0, 0.0, 0.0
        
        if len(class_predictions) == 0:
            return 0.0, 0.0, 0.0
        
        # 按置信度排序預測
        class_predictions.sort(key=lambda x: x['score'], reverse=True)
        
        # 初始化 TP 和 FP
        tp = np.zeros(len(class_predictions))
        fp = np.zeros(len(class_predictions))
        
        # 按圖像分組真實標籤
        gt_by_image = defaultdict(list)
        for gt in class_gts:
            gt_by_image[gt['image_id']].append(gt)
        
        # 匹配預測到真實
        for pred_idx, pred in enumerate(class_predictions):
            image_id = pred['image_id']
            image_gts = gt_by_image.get(image_id, [])
            
            if len(image_gts) == 0:
                fp[pred_idx] = 1
                continue
            
            # 找到最大 IoU 的真實
            max_iou = 0
            max_gt_idx = -1
            for gt_idx, gt in enumerate(image_gts):
                if gt['used']:
                    continue
                
                iou = self.compute_iou(pred['bbox'], gt['bbox'])
                if iou > max_iou:
                    max_iou = iou
                    max_gt_idx = gt_idx
            
            if max_iou >= self.iou_threshold and max_gt_idx >= 0:
                tp[pred_idx] = 1
                image_gts[max_gt_idx]['used'] = True
            else:
                fp[pred_idx] = 1
        
        # 計算累積 TP 和 FP
        tp_cumsum = np.cumsum(tp)
        fp_cumsum = np.cumsum(fp)
        
        # 計算 Precision 和 Recall
        recalls = tp_cumsum / len(class_gts)
        precisions = tp_cumsum / (tp_cumsum + fp_cumsum)
        
        # 計算 AP（使用 11-點插值）
        ap = 0.0
        for t in np.arange(0., 1.1, 0.1):
            if np.sum(recalls >= t) == 0:
                p = 0
            else:
                p = np.max(precisions[recalls >= t])
            ap += p / 11.0
        
        # 返回最後的 Precision 和 Recall
        precision = precisions[-1] if len(precisions) > 0 else 0.0
        recall = recalls[-1] if len(recalls) > 0 else 0.0
        
        return ap, precision, recall
    
    def compute_map(self) -> Tuple[float, Dict[str, float]]:
        """
        計算 mAP（Mean Average Precision）
        
        Returns:
            (mAP, 詳細指標字典)
        """
        aps = []
        details = {}
        
        for class_id in range(self.num_classes):
            ap, precision, recall = self.compute_ap(class_id)
            aps.append(ap)
            details[f'class_{class_id}'] = {
                'AP': ap,
                'Precision': precision,
                'Recall': recall
            }
        
        mAP = np.mean(aps) if len(aps) > 0 else 0.0
        details['mAP'] = mAP
        
        return mAP, details
    
    def compute_f1(self, class_id: int) -> float:
        """計算 F1 分數"""
        _, precision, recall = self.compute_ap(class_id)
        
        if precision + recall == 0:
            return 0.0
        
        f1 = 2 * (precision * recall) / (precision + recall)
        return f1


class AverageMeter:
    """用於追蹤平均值的計數器"""
    
    def __init__(self, name: str = 'Metric'):
        """初始化平均計數器"""
        self.name = name
        self.reset()
    
    def reset(self):
        """重置計數器"""
        self.val = 0.0
        self.avg = 0.0
        self.sum = 0.0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        """
        更新計數器
        
        Args:
            val: 新值
            n: 數量（用於加權平均）
        """
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0.0
    
    def __str__(self) -> str:
        return f"{self.name}: {self.avg:.4f}"


class ConfusionMatrix:
    """混淆矩陣用於多類別分類評估"""
    
    def __init__(self, num_classes: int):
        """初始化混淆矩陣"""
        self.num_classes = num_classes
        self.matrix = np.zeros((num_classes, num_classes))
    
    def update(self, predictions: np.ndarray, targets: np.ndarray):
        """
        更新混淆矩陣
        
        Args:
            predictions: 預測的類別
            targets: 真實的類別
        """
        for pred, target in zip(predictions, targets):
            self.matrix[target, pred] += 1
    
    def get_metrics(self) -> Dict[str, float]:
        """
        計算精度指標
        
        Returns:
            包含 Accuracy、Precision、Recall、F1 的字典
        """
        # 總準確度
        correct = np.trace(self.matrix)
        total = np.sum(self.matrix)
        accuracy = correct / total if total > 0 else 0.0
        
        # 各類別指標
        precisions = []
        recalls = []
        f1_scores = []
        
        for i in range(self.num_classes):
            tp = self.matrix[i, i]
            fp = np.sum(self.matrix[:, i]) - tp
            fn = np.sum(self.matrix[i, :]) - tp
            
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
            
            precisions.append(precision)
            recalls.append(recall)
            f1_scores.append(f1)
        
        return {
            'Accuracy': accuracy,
            'Macro_Precision': np.mean(precisions),
            'Macro_Recall': np.mean(recalls),
            'Macro_F1': np.mean(f1_scores),
        }


class Timer:
    """簡單的計時器"""
    
    def __init__(self):
        """初始化計時器"""
        self.times = []
    
    def __enter__(self):
        """進入上下文管理器"""
        import time
        self.start = time.time()
        return self
    
    def __exit__(self, *args):
        """退出上下文管理器"""
        import time
        self.times.append(time.time() - self.start)
    
    @property
    def average_time(self) -> float:
        """獲取平均耗時"""
        return np.mean(self.times) if len(self.times) > 0 else 0.0
    
    @property
    def total_time(self) -> float:
        """獲取總耗時"""
        return np.sum(self.times)
    
    def __str__(self) -> str:
        return f"Average time: {self.average_time:.4f}s, Total time: {self.total_time:.2f}s"
