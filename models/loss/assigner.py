"""
目標分配模塊 (Label Assignment)
將真實標籤映射到模型輸出網格，是目標檢測中最關鍵的一環
"""
import torch
import torch.nn.functional as F


class TaskAlignedAssigner:
    """
    任務對齊分配器 (Task-Aligned Assigner)
    
    基於預測的分類置信度和 IoU 的加權組合來分配標籤，
    這比簡單的 IoU 分配更有效。
    
    策略：
    1. 計算所有預測和真實框的 IoU
    2. 計算預測的分類置信度
    3. 使用加權得分（alignment score）進行分配
    4. 使用 OTA（最優運輸分配）優化分配
    """
    
    def __init__(self,
                 num_classes=80,
                 topk=13,
                 alpha=1.0,
                 beta=6.0,
                 eps=1e-7):
        """
        初始化分配器
        
        Args:
            num_classes (int): 類別數
            topk (int): 每個真實框選擇 top-k 個預測
            alpha (float): 分類置信度權重
            beta (float): IoU 權重
            eps (float): 數值穩定性
        """
        self.num_classes = num_classes
        self.topk = topk
        self.alpha = alpha
        self.beta = beta
        self.eps = eps
    
    def assign(self, pred_scores, pred_bboxes, gt_bboxes, gt_classes, fg_mask):
        """
        執行目標分配
        
        Args:
            pred_scores (Tensor): 預測分類得分 [num_anchors, num_classes]
            pred_bboxes (Tensor): 預測邊界框 [num_anchors, 4]
            gt_bboxes (Tensor): 真實邊界框 [num_gt, 4]
            gt_classes (Tensor): 真實類別 [num_gt]
            fg_mask (Tensor): 前景掩碼 [num_anchors]，表示可能的前景
        
        Returns:
            dict: 包含分配結果的字典
                - assigned_labels: [num_anchors, num_classes] 標籤張量
                - assigned_classes: [num_anchors] 類別索引
                - assigned_bboxes: [num_anchors, 4] 目標邊界框
                - fg_mask: [num_anchors] 更新後的前景掩碼
                - num_pos: int 正樣本數
        """
        num_anchors = pred_scores.shape[0]
        num_gt = gt_bboxes.shape[0]
        
        if num_gt == 0:
            # 沒有真實框，全部為負樣本
            return self._create_empty_assignment(num_anchors, pred_scores.device)
        
        # 1. 計算 IoU 矩陣 [num_anchors, num_gt]
        iou_matrix = self._calculate_iou_matrix(pred_bboxes, gt_bboxes)
        
        # 2. 計算對齊得分 (Alignment Score)
        # 對齊得分 = pred_score^alpha * iou^beta
        alignment_scores = self._calculate_alignment_scores(
            pred_scores, gt_classes, iou_matrix
        )
        
        # 3. 執行最優運輸分配 (OTA)
        assigned_gt_inds, fg_mask_updated = self._optimal_transport_assign(
            alignment_scores, iou_matrix, fg_mask, num_gt
        )
        
        # 4. 生成標籤
        assigned_labels = torch.zeros(
            num_anchors, self.num_classes, 
            dtype=pred_scores.dtype,
            device=pred_scores.device
        )
        
        assigned_bboxes = torch.zeros_like(pred_bboxes)
        assigned_classes = torch.full(
            (num_anchors,), -1,
            dtype=torch.long,
            device=pred_scores.device
        )
        
        # 為正樣本設置標籤
        pos_inds = assigned_gt_inds >= 0
        if pos_inds.sum() > 0:
            gt_inds = assigned_gt_inds[pos_inds]
            assigned_classes[pos_inds] = gt_classes[gt_inds]
            assigned_labels[pos_inds, gt_classes[gt_inds]] = 1.0
            assigned_bboxes[pos_inds] = gt_bboxes[gt_inds]
        
        return {
            'assigned_labels': assigned_labels,
            'assigned_classes': assigned_classes,
            'assigned_bboxes': assigned_bboxes,
            'fg_mask': fg_mask_updated,
            'num_pos': pos_inds.sum().item()
        }
    
    def _calculate_iou_matrix(self, pred_boxes, gt_boxes):
        """
        計算預測框和真實框之間的 IoU 矩陣
        
        Args:
            pred_boxes (Tensor): [num_anchors, 4] 格式 (cx, cy, w, h)
            gt_boxes (Tensor): [num_gt, 4] 格式 (cx, cy, w, h)
        
        Returns:
            Tensor: [num_anchors, num_gt] IoU 矩陣
        """
        # 轉換格式
        pred_boxes_xyxy = self._cxcywh_to_xyxy(pred_boxes)  # [num_anchors, 4]
        gt_boxes_xyxy = self._cxcywh_to_xyxy(gt_boxes)      # [num_gt, 4]
        
        num_anchors = pred_boxes_xyxy.shape[0]
        num_gt = gt_boxes_xyxy.shape[0]
        
        # 擴展維度用於廣播 [num_anchors, 1, 4] 和 [1, num_gt, 4]
        pred_expanded = pred_boxes_xyxy.unsqueeze(1)  # [num_anchors, 1, 4]
        gt_expanded = gt_boxes_xyxy.unsqueeze(0)      # [1, num_gt, 4]
        
        # 計算交集
        inter_x1 = torch.max(pred_expanded[..., 0], gt_expanded[..., 0])
        inter_y1 = torch.max(pred_expanded[..., 1], gt_expanded[..., 1])
        inter_x2 = torch.min(pred_expanded[..., 2], gt_expanded[..., 2])
        inter_y2 = torch.min(pred_expanded[..., 3], gt_expanded[..., 3])
        
        inter_w = (inter_x2 - inter_x1).clamp(min=0)
        inter_h = (inter_y2 - inter_y1).clamp(min=0)
        inter_area = inter_w * inter_h
        
        # 計算並集
        pred_area = (pred_expanded[..., 2] - pred_expanded[..., 0]) * \
                    (pred_expanded[..., 3] - pred_expanded[..., 1])
        gt_area = (gt_expanded[..., 2] - gt_expanded[..., 0]) * \
                  (gt_expanded[..., 3] - gt_expanded[..., 1])
        union_area = pred_area + gt_area - inter_area
        
        # 計算 IoU
        iou = inter_area / (union_area + self.eps)  # [num_anchors, num_gt]
        
        return iou
    
    def _calculate_alignment_scores(self, pred_scores, gt_classes, iou_matrix):
        """
        計算對齊得分
        對齊得分用預測分類置信度和 IoU 加權組合
        
        Args:
            pred_scores (Tensor): [num_anchors, num_classes]
            gt_classes (Tensor): [num_gt]
            iou_matrix (Tensor): [num_anchors, num_gt]
        
        Returns:
            Tensor: [num_anchors, num_gt] 對齊得分
        """
        num_anchors = pred_scores.shape[0]
        num_gt = gt_classes.shape[0]
        
        # 獲取每個 GT 對應的預測分類得分
        # pred_scores[:, gt_classes] [num_anchors, num_gt]
        cls_scores = pred_scores[:, gt_classes].sigmoid()  # [num_anchors, num_gt]
        
        # 對齊得分 = cls_score^alpha * iou^beta
        alignment_scores = (cls_scores ** self.alpha) * (iou_matrix ** self.beta)
        
        return alignment_scores
    
    def _optimal_transport_assign(self, alignment_scores, iou_matrix, fg_mask, num_gt):
        """
        執行最優運輸分配 (OTA 的簡化版本)
        
        使用貪心算法進行簡化的最優分配
        
        Args:
            alignment_scores (Tensor): [num_anchors, num_gt] 對齊得分
            iou_matrix (Tensor): [num_anchors, num_gt] IoU 矩陣
            fg_mask (Tensor): [num_anchors] 前景掩碼
            num_gt (int): 真實框數
        
        Returns:
            tuple: (assigned_gt_inds, fg_mask_updated)
                - assigned_gt_inds: [num_anchors] GT 索引，-1 表示負樣本
                - fg_mask_updated: [num_anchors] 更新後的前景掩碼
        """
        num_anchors = alignment_scores.shape[0]
        device = alignment_scores.device
        
        # 初始化分配結果，-1 表示未分配
        assigned_gt_inds = torch.full(
            (num_anchors,), -1,
            dtype=torch.long,
            device=device
        )
        
        # 複製前景掩碼
        fg_mask_updated = fg_mask.clone()
        
        # 對每個 GT 進行分配
        for gt_idx in range(num_gt):
            # 獲取該 GT 的對齐得分 [num_anchors]
            gt_alignment_scores = alignment_scores[:, gt_idx]
            
            # 只考慮前景候選
            gt_alignment_scores[~fg_mask] = -1
            
            # 計算每個 GT 應該分配多少個正樣本
            # 基於 IoU 的動態 topk
            gt_iou = iou_matrix[:, gt_idx]
            dynamic_topk = max(1, min(self.topk, int((gt_iou > 0.1).sum().item())))
            
            # 獲取 top-k 個最佳預測
            topk_scores, topk_inds = torch.topk(
                gt_alignment_scores, 
                k=min(dynamic_topk, num_anchors),
                dim=0
            )
            
            # 只分配得分為正的預測
            valid_mask = topk_scores > 0
            valid_inds = topk_inds[valid_mask]
            
            # 為這些預測分配該 GT
            for anchor_idx in valid_inds:
                # 如果已分配給另一個 GT，比較得分
                if assigned_gt_inds[anchor_idx] >= 0:
                    # 比較得分，使用更好的分配
                    prev_gt_idx = assigned_gt_inds[anchor_idx]
                    if alignment_scores[anchor_idx, gt_idx] > \
                       alignment_scores[anchor_idx, prev_gt_idx]:
                        assigned_gt_inds[anchor_idx] = gt_idx
                else:
                    assigned_gt_inds[anchor_idx] = gt_idx
        
        # 更新前景掩碼
        fg_mask_updated = (assigned_gt_inds >= 0)
        
        return assigned_gt_inds, fg_mask_updated
    
    @staticmethod
    def _cxcywh_to_xyxy(boxes):
        """(cx, cy, w, h) → (x1, y1, x2, y2)"""
        cx, cy, w, h = boxes.unbind(-1)
        x1 = cx - w / 2
        y1 = cy - h / 2
        x2 = cx + w / 2
        y2 = cy + h / 2
        return torch.stack([x1, y1, x2, y2], dim=-1)
    
    @staticmethod
    def _create_empty_assignment(num_anchors, device):
        """當沒有真實框時的空分配"""
        return {
            'assigned_labels': torch.zeros(
                num_anchors, 80, dtype=torch.float32, device=device
            ),
            'assigned_classes': torch.full(
                (num_anchors,), -1, dtype=torch.long, device=device
            ),
            'assigned_bboxes': torch.zeros(
                num_anchors, 4, dtype=torch.float32, device=device
            ),
            'fg_mask': torch.zeros(
                num_anchors, dtype=torch.bool, device=device
            ),
            'num_pos': 0
        }


class SimpleAssigner:
    """
    簡單分配器 - 基於 IoU 的貪心分配
    
    用於快速驗證，性能可能低於 TaskAlignedAssigner
    但計算速度更快且易於理解
    """
    
    def __init__(self, num_classes=80, iou_threshold=0.5, eps=1e-7):
        """
        初始化
        
        Args:
            num_classes (int): 類別數
            iou_threshold (float): IoU 分配閾值
            eps (float): 數值穩定性
        """
        self.num_classes = num_classes
        self.iou_threshold = iou_threshold
        self.eps = eps
    
    def assign(self, pred_scores, pred_bboxes, gt_bboxes, gt_classes, fg_mask):
        """
        執行簡單的 IoU 基礎分配
        """
        num_anchors = pred_scores.shape[0]
        num_gt = gt_bboxes.shape[0]
        
        if num_gt == 0:
            return TaskAlignedAssigner._create_empty_assignment(
                num_anchors, pred_scores.device
            )
        
        # 計算 IoU 矩陣
        assigner = TaskAlignedAssigner(self.num_classes)
        iou_matrix = assigner._calculate_iou_matrix(pred_bboxes, gt_bboxes)
        
        assigned_gt_inds = torch.full(
            (num_anchors,), -1,
            dtype=torch.long,
            device=pred_scores.device
        )
        
        # 為每個真實框分配最佳預測
        for gt_idx in range(num_gt):
            iou_with_gt = iou_matrix[:, gt_idx]
            
            # 找最大 IoU 的預測
            max_iou, max_ind = iou_with_gt.max(dim=0)
            
            # 如果 IoU 高於閾值，分配該預測
            if max_iou > self.iou_threshold:
                assigned_gt_inds[max_ind] = gt_idx
        
        # 生成標籤
        assigned_labels = torch.zeros(
            num_anchors, self.num_classes,
            dtype=pred_scores.dtype,
            device=pred_scores.device
        )
        assigned_bboxes = torch.zeros_like(pred_bboxes)
        assigned_classes = torch.full(
            (num_anchors,), -1,
            dtype=torch.long,
            device=pred_scores.device
        )
        
        pos_inds = assigned_gt_inds >= 0
        if pos_inds.sum() > 0:
            gt_inds = assigned_gt_inds[pos_inds]
            assigned_classes[pos_inds] = gt_classes[gt_inds]
            assigned_labels[pos_inds, gt_classes[gt_inds]] = 1.0
            assigned_bboxes[pos_inds] = gt_bboxes[gt_inds]
        
        fg_mask_updated = pos_inds
        
        return {
            'assigned_labels': assigned_labels,
            'assigned_classes': assigned_classes,
            'assigned_bboxes': assigned_bboxes,
            'fg_mask': fg_mask_updated,
            'num_pos': pos_inds.sum().item()
        }
