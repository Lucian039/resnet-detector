"""
推理後處理模組 
座標解碼和非極大值抑制 (NMS)
"""
import torch
import torch.nn as nn
import numpy as np
from typing import List, Dict, Tuple, Optional
from torchvision.ops import nms as tv_nms


class Decoder:
    """
    座標解碼器 - 將預測的邊界框從模型座標空間轉換回原始影像座標
    
    處理的轉換：
    1. 特徵圖座標 -> 原始影像座標
    2. 中心格式 (cx, cy, w, h) -> 角落格式 (x1, y1, x2, y2)
    3. 縮放調整
    """
    
    def __init__(self, input_size: int = 416, output_size: int = 416):
        """
        初始化解碼器
        
        Args:
            input_size: 模型輸入大小
            output_size: 特徵圖輸出大小
        """
        self.input_size = input_size
        self.output_size = output_size
        self.scale = input_size / output_size
    
    def decode(self, 
               predictions: torch.Tensor,
               image_sizes: Optional[List[Tuple[int, int]]] = None,
               stride: int = 1) -> torch.Tensor:
        """
        解碼預測的邊界框
        
        Args:
            predictions: 預測張量，形狀 [num_predictions, 6]
                        列：[x, y, w, h, conf, class_id]
            image_sizes: 原始影像大小 [(h, w), ...]
            stride: 特徵圖步長
            
        Returns:
            解碼後的邊界框 [num_predictions, 6]
            列：[x1, y1, x2, y2, conf, class_id]
        """
        if predictions.shape[0] == 0:
            return predictions
        
        # 複製以避免修改原始數據
        decoded = predictions.clone().float()
        
        # 從中心格式轉換為角落格式 (cx, cy, w, h) -> (x1, y1, x2, y2)
        cx, cy, w, h = decoded[:, 0], decoded[:, 1], decoded[:, 2], decoded[:, 3]
        
        # 計算邊界框角落座標
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        
        # 更新張量中的座標
        decoded[:, 0] = x1
        decoded[:, 1] = y1
        decoded[:, 2] = x2
        decoded[:, 3] = y2
        
        # 縮放到步長
        decoded[:, :4] *= stride
        
        # 限制在邊界內
        if image_sizes is not None and len(image_sizes) > 0:
            h_img, w_img = image_sizes[0]  # 假設批大小為 1 或使用第一個圖像大小
            decoded[:, 0] = torch.clamp(decoded[:, 0], min=0, max=w_img)  # x1
            decoded[:, 1] = torch.clamp(decoded[:, 1], min=0, max=h_img)  # y1
            decoded[:, 2] = torch.clamp(decoded[:, 2], min=0, max=w_img)  # x2
            decoded[:, 3] = torch.clamp(decoded[:, 3], min=0, max=h_img)  # y2
        
        return decoded
    
    def decode_batch(self,
                     predictions_list: List[torch.Tensor],
                     image_sizes: List[Tuple[int, int]],
                     strides: List[int]) -> List[torch.Tensor]:
        """
        批量解碼（來自不同縮放級別的預測）
        
        Args:
            predictions_list: 預測列表，每個元素是 [num_pred, 6] 張量
            image_sizes: 影像大小列表
            strides: 每個預測層的步長列表
            
        Returns:
            解碼後的預測列表
        """
        decoded_list = []
        for preds, stride in zip(predictions_list, strides):
            decoded = self.decode(preds, image_sizes, stride)
            decoded_list.append(decoded)
        
        return decoded_list


class NMSProcessor:
    """
    非極大值抑制 (NMS) 處理器
    過濾重疊的低置信度邊界框
    """
    
    def __init__(self, 
                 iou_threshold: float = 0.5,
                 conf_threshold: float = 0.5,
                 max_detections: int = 300):
        """
        初始化 NMS 處理器
        
        Args:
            iou_threshold: IoU 閾值（用於 NMS）
            conf_threshold: 置信度閾值
            max_detections: 最大檢測數量
        """
        self.iou_threshold = iou_threshold
        self.conf_threshold = conf_threshold
        self.max_detections = max_detections
    
    def apply_nms(self, 
                  boxes: torch.Tensor,
                  scores: torch.Tensor,
                  class_ids: torch.Tensor) -> torch.Tensor:
        """
        應用 NMS 算法
        
        Args:
            boxes: 邊界框 [num_boxes, 4]，格式 (x1, y1, x2, y2)
            scores: 置信度分數 [num_boxes]
            class_ids: 類別 ID [num_boxes]
            
        Returns:
            保留的索引 [num_kept]
        """
        # 過濾低置信度
        keep_conf = scores >= self.conf_threshold
        boxes = boxes[keep_conf]
        scores = scores[keep_conf]
        class_ids = class_ids[keep_conf]
        
        if boxes.shape[0] == 0:
            return torch.tensor([], dtype=torch.long, device=boxes.device)
        
        # 按類別進行 NMS
        keep_indices = []
        
        for class_id in torch.unique(class_ids):
            # 獲取該類別的索引
            class_mask = class_ids == class_id
            class_boxes = boxes[class_mask]
            class_scores = scores[class_mask]
            
            # 應用 torchvision 的 NMS
            if class_boxes.shape[0] > 0:
                nms_keep = tv_nms(class_boxes, class_scores, self.iou_threshold)
                
                # 轉換回原始索引
                class_indices = torch.where(class_mask)[0]
                keep_indices.extend(class_indices[nms_keep].tolist())
        
        keep_indices = torch.tensor(keep_indices, dtype=torch.long, device=boxes.device)
        
        # 按分數排序並選擇前 max_detections
        if keep_indices.shape[0] > self.max_detections:
            # 獲取原始索引對應的分數
            keep_scores = scores[keep_conf][keep_indices]
            _, top_indices = torch.topk(keep_scores, self.max_detections)
            keep_indices = keep_indices[top_indices]
        
        return keep_indices
    
    def process(self,
                detections: torch.Tensor) -> torch.Tensor:
        """
        處理檢測結果（包含 NMS 和篩選）
        
        Args:
            detections: [num_detections, 6]
                       列：[x1, y1, x2, y2, conf, class_id]
            
        Returns:
            [num_kept, 6] 的保留檢測
        """
        if detections.shape[0] == 0:
            return detections
        
        boxes = detections[:, :4]
        scores = detections[:, 4]
        class_ids = detections[:, 5].long()
        
        kept_indices = self.apply_nms(boxes, scores, class_ids)
        
        return detections[kept_indices]


class SoftNMS:
    """
    軟非極大值抑制 (Soft-NMS)
    而不是移除重疊的框，而是降低其置信度
    """
    
    def __init__(self,
                 iou_threshold: float = 0.5,
                 sigma: float = 0.5,
                 score_threshold: float = 0.001):
        """
        初始化 Soft-NMS
        
        Args:
            iou_threshold: IoU 閾值
            sigma: 高斯衰減參數
            score_threshold: 最小分數閾值
        """
        self.iou_threshold = iou_threshold
        self.sigma = sigma
        self.score_threshold = score_threshold
    
    def compute_iou(self, box1, box2):
        """計算兩個邊界框的 IoU"""
        x1_min, y1_min, x1_max, y1_max = box1
        x2_min, y2_min, x2_max, y2_max = box2
        
        # 計算交集
        inter_xmin = max(x1_min, x2_min)
        inter_ymin = max(y1_min, y2_min)
        inter_xmax = min(x1_max, x2_max)
        inter_ymax = min(y1_max, y2_max)
        
        inter_width = max(0, inter_xmax - inter_xmin)
        inter_height = max(0, inter_ymax - inter_ymin)
        inter_area = inter_width * inter_height
        
        # 計算並集
        box1_area = (x1_max - x1_min) * (y1_max - y1_min)
        box2_area = (x2_max - x2_min) * (y2_max - y2_min)
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def process(self, detections: torch.Tensor) -> torch.Tensor:
        """
        應用 Soft-NMS
        
        Args:
            detections: [num_detections, 6]
                       列：[x1, y1, x2, y2, conf, class_id]
            
        Returns:
            處理後的檢測
        """
        if detections.shape[0] == 0:
            return detections
        
        detections = detections.cpu().numpy()
        
        # 按置信度排序
        sorted_indices = np.argsort(-detections[:, 4])
        detections = detections[sorted_indices]
        
        for i in range(len(detections)):
            if detections[i, 4] < self.score_threshold:
                continue
            
            for j in range(i + 1, len(detections)):
                if detections[j, 4] < self.score_threshold:
                    continue
                
                iou = self.compute_iou(
                    detections[i, :4],
                    detections[j, :4]
                )
                
                # 應用高斯衰減
                if iou > self.iou_threshold:
                    detections[j, 4] *= np.exp(-iou ** 2 / self.sigma)
        
        # 過濾低分數
        keep_mask = detections[:, 4] >= self.score_threshold
        detections = detections[keep_mask]
        
        return torch.from_numpy(detections).float()


class PostProcessor:
    """
    完整的後處理管道
    組合座標解碼、NMS 和結果格式化
    """
    
    def __init__(self,
                 input_size: int = 416,
                 output_size: int = 416,
                 iou_threshold: float = 0.5,
                 conf_threshold: float = 0.5,
                 max_detections: int = 300,
                 use_soft_nms: bool = False):
        """
        初始化後處理器
        
        Args:
            input_size: 模型輸入大小
            output_size: 特徵圖輸出大小
            iou_threshold: NMS IoU 閾值
            conf_threshold: 置信度閾值
            max_detections: 最大檢測數
            use_soft_nms: 是否使用 Soft-NMS
        """
        self.decoder = Decoder(input_size, output_size)
        
        if use_soft_nms:
            self.nms = SoftNMS(iou_threshold=iou_threshold)
        else:
            self.nms = NMSProcessor(
                iou_threshold=iou_threshold,
                conf_threshold=conf_threshold,
                max_detections=max_detections
            )
        
        self.conf_threshold = conf_threshold
        self.use_soft_nms = use_soft_nms
    
    def __call__(self,
                 predictions: torch.Tensor,
                 image_sizes: Optional[List[Tuple[int, int]]] = None,
                 stride: int = 1) -> Dict[str, torch.Tensor]:
        """
        完整的後處理流程
        
        Args:
            predictions: [num_predictions, 6]
                        列：[cx, cy, w, h, conf, class_id]
            image_sizes: 原始影像大小
            stride: 特徵圖步長
            
        Returns:
            字典包含：
            - 'boxes': [num_kept, 4] - 邊界框 (x1, y1, x2, y2)
            - 'scores': [num_kept] - 置信度分數
            - 'class_ids': [num_kept] - 類別 ID
            - 'detections': [num_kept, 6] - 完整檢測
        """
        if predictions.shape[0] == 0:
            return {
                'boxes': torch.tensor([], dtype=torch.float32),
                'scores': torch.tensor([], dtype=torch.float32),
                'class_ids': torch.tensor([], dtype=torch.long),
                'detections': torch.zeros((0, 6), dtype=torch.float32)
            }
        
        # 1. 座標解碼
        decoded = self.decoder.decode(predictions, image_sizes, stride)
        
        # 2. NMS 處理
        if self.use_soft_nms:
            nms_result = self.nms.process(decoded)
        else:
            nms_result = self.nms.process(decoded)
        
        if nms_result.shape[0] == 0:
            return {
                'boxes': torch.tensor([], dtype=torch.float32),
                'scores': torch.tensor([], dtype=torch.float32),
                'class_ids': torch.tensor([], dtype=torch.long),
                'detections': torch.zeros((0, 6), dtype=torch.float32)
            }
        
        # 3. 提取結果
        boxes = nms_result[:, :4]
        scores = nms_result[:, 4]
        class_ids = nms_result[:, 5].long()
        
        return {
            'boxes': boxes,
            'scores': scores,
            'class_ids': class_ids,
            'detections': nms_result
        }
    
    def format_results(self,
                       results: Dict[str, torch.Tensor],
                       class_names: Optional[List[str]] = None) -> List[Dict]:
        """
        格式化結果為易讀的格式
        
        Args:
            results: 後處理結果
            class_names: 類別名稱列表
            
        Returns:
            格式化的檢測列表
        """
        boxes = results['boxes'].cpu().numpy()
        scores = results['scores'].cpu().numpy()
        class_ids = results['class_ids'].cpu().numpy()
        
        formatted = []
        for i, (box, score, class_id) in enumerate(zip(boxes, scores, class_ids)):
            detection = {
                'index': i,
                'x1': float(box[0]),
                'y1': float(box[1]),
                'x2': float(box[2]),
                'y2': float(box[3]),
                'score': float(score),
                'class_id': int(class_id),
                'width': float(box[2] - box[0]),
                'height': float(box[3] - box[1]),
            }
            
            if class_names is not None and int(class_id) < len(class_names):
                detection['class_name'] = class_names[int(class_id)]
            
            formatted.append(detection)
        
        return formatted


# 便利函數
def decode_predictions(predictions: torch.Tensor,
                       input_size: int = 416,
                       output_size: int = 416,
                       stride: int = 1) -> torch.Tensor:
    """
    快速座標解碼
    
    Args:
        predictions: [num_pred, 6] (cx, cy, w, h, conf, class_id)
        input_size: 模型輸入大小
        output_size: 特徵圖大小
        stride: 步長
        
    Returns:
        [num_pred, 6] (x1, y1, x2, y2, conf, class_id)
    """
    decoder = Decoder(input_size, output_size)
    return decoder.decode(predictions, stride=stride)


def apply_nms(detections: torch.Tensor,
              iou_threshold: float = 0.5,
              conf_threshold: float = 0.5) -> torch.Tensor:
    """
    快速 NMS 應用
    
    Args:
        detections: [num_detections, 6] (x1, y1, x2, y2, conf, class_id)
        iou_threshold: IoU 閾值
        conf_threshold: 置信度閾值
        
    Returns:
        篩選後的檢測
    """
    nms_processor = NMSProcessor(iou_threshold, conf_threshold)
    return nms_processor.process(detections)
