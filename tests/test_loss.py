"""
損失函數和目標分配測試
"""
import torch
import sys
from pathlib import Path

# 添加父目錄到路徑
sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from models.loss import (
    BCELoss, GIoULoss, FocalLoss, CombinedLoss,
    TaskAlignedAssigner, SimpleAssigner
)


def test_bce_loss():
    """測試 BCE 損失"""
    print("\n" + "="*60)
    print("Testing BCE Loss")
    print("="*60)
    
    bce_loss = BCELoss(reduction='mean')
    
    # 創建測試數據
    batch_size = 2
    num_anchors = 100
    num_classes = 80
    
    pred = torch.randn(batch_size, num_anchors, num_classes)
    target = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()
    
    loss = bce_loss(pred, target)
    
    print(f"Pred shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    print(f"BCE Loss: {loss.item():.4f}")
    
    assert loss > 0, "Loss should be positive"
    print("✓ BCE Loss test passed!")


def test_giou_loss():
    """測試 GIoU 損失"""
    print("\n" + "="*60)
    print("Testing GIoU Loss")
    print("="*60)
    
    giou_loss = GIoULoss(reduction='mean')
    
    # 創建測試數據 (cx, cy, w, h)
    batch_size = 2
    num_anchors = 50
    
    # 預測框
    pred_boxes = torch.randn(batch_size, num_anchors, 4).abs()
    pred_boxes[:, :, 2:] = torch.clamp(pred_boxes[:, :, 2:], min=1)  # 確保寬高為正
    
    # 真實框（略微偏移的預測框）
    target_boxes = pred_boxes + torch.randn_like(pred_boxes) * 0.1
    target_boxes[:, :, 2:] = torch.clamp(target_boxes[:, :, 2:], min=1)
    
    loss = giou_loss(pred_boxes, target_boxes)
    
    print(f"Pred boxes shape: {pred_boxes.shape}")
    print(f"Target boxes shape: {target_boxes.shape}")
    print(f"GIoU Loss: {loss.item():.4f}")
    
    # 當框完全相同時，損失應該接近 0
    loss_same = giou_loss(pred_boxes, pred_boxes)
    print(f"GIoU Loss (same boxes): {loss_same.item():.4f}")
    assert loss_same < 0.1, "Loss for same boxes should be close to 0"
    
    print("✓ GIoU Loss test passed!")


def test_focal_loss():
    """測試 Focal Loss"""
    print("\n" + "="*60)
    print("Testing Focal Loss")
    print("="*60)
    
    focal_loss = FocalLoss(alpha=0.25, gamma=2.0, reduction='mean')
    
    # 創建測試數據
    batch_size = 2
    num_anchors = 100
    num_classes = 80
    
    pred = torch.randn(batch_size, num_anchors, num_classes)
    target = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()
    
    loss = focal_loss(pred, target)
    
    print(f"Pred shape: {pred.shape}")
    print(f"Target shape: {target.shape}")
    print(f"Focal Loss: {loss.item():.4f}")
    
    assert loss > 0, "Loss should be positive"
    print("✓ Focal Loss test passed!")


def test_combined_loss():
    """測試組合損失"""
    print("\n" + "="*60)
    print("Testing Combined Loss")
    print("="*60)
    
    combined_loss = CombinedLoss(
        cls_loss_weight=1.0,
        conf_loss_weight=1.0,
        reg_loss_weight=2.0,
        use_focal=False
    )
    
    # 創建測試數據
    batch_size = 2
    num_anchors = 50
    num_classes = 80
    
    pred_cls = torch.randn(batch_size, num_anchors, num_classes)
    pred_conf = torch.randn(batch_size, num_anchors, 1)
    pred_boxes = torch.randn(batch_size, num_anchors, 4).abs()
    pred_boxes[:, :, 2:] = torch.clamp(pred_boxes[:, :, 2:], min=1)
    
    target_cls = torch.randint(0, 2, (batch_size, num_anchors, num_classes)).float()
    target_conf = torch.randint(0, 2, (batch_size, num_anchors, 1)).float()
    target_boxes = pred_boxes + torch.randn_like(pred_boxes) * 0.05
    target_boxes[:, :, 2:] = torch.clamp(target_boxes[:, :, 2:], min=1)
    
    mask = target_conf.squeeze(-1) > 0.5  # 正樣本掩碼
    
    result = combined_loss(
        pred_cls, pred_conf, pred_boxes,
        target_cls, target_conf, target_boxes,
        mask=mask
    )
    
    print(f"Pred cls shape: {pred_cls.shape}")
    print(f"Pred boxes shape: {pred_boxes.shape}")
    print(f"Positives: {mask.sum().item()}")
    print(f"Total loss: {result['total_loss'].item():.4f}")
    print(f"  - Cls loss: {result['cls_loss']:.4f}")
    print(f"  - Conf loss: {result['conf_loss'].item():.4f}")
    print(f"  - Reg loss: {result['reg_loss']:.4f}")
    
    assert result['total_loss'] > 0, "Total loss should be positive"
    print("✓ Combined Loss test passed!")


def test_task_aligned_assigner():
    """測試任務對齊分配器"""
    print("\n" + "="*60)
    print("Testing Task-Aligned Assigner")
    print("="*60)
    
    assigner = TaskAlignedAssigner(
        num_classes=80,
        topk=13,
        alpha=1.0,
        beta=6.0
    )
    
    # 模擬數據
    num_anchors = 100
    num_gt = 5
    
    # 預測分類得分 [num_anchors, num_classes]
    pred_scores = torch.randn(num_anchors, 80)
    
    # 預測邊界框 [num_anchors, 4] (cx, cy, w, h)
    pred_bboxes = torch.randn(num_anchors, 4).abs()
    pred_bboxes[:, 2:] = torch.clamp(pred_bboxes[:, 2:], min=0.1)
    
    # 真實邊界框 [num_gt, 4]
    gt_bboxes = torch.randn(num_gt, 4).abs()
    gt_bboxes[:, 2:] = torch.clamp(gt_bboxes[:, 2:], min=0.5)
    
    # 真實類別 [num_gt]
    gt_classes = torch.randint(0, 80, (num_gt,))
    
    # 前景掩碼 (所有都是前景候選)
    fg_mask = torch.ones(num_anchors, dtype=torch.bool)
    
    # 執行分配
    assignment = assigner.assign(
        pred_scores, pred_bboxes, gt_bboxes, gt_classes, fg_mask
    )
    
    print(f"Number of anchors: {num_anchors}")
    print(f"Number of GT boxes: {num_gt}")
    print(f"Assigned labels shape: {assignment['assigned_labels'].shape}")
    print(f"Assigned classes shape: {assignment['assigned_classes'].shape}")
    print(f"Assigned bboxes shape: {assignment['assigned_bboxes'].shape}")
    print(f"Positive samples: {assignment['num_pos']}")
    print(f"FG mask ratio: {assignment['fg_mask'].sum().item() / num_anchors:.2%}")
    
    assert assignment['assigned_labels'].shape == (num_anchors, 80)
    assert assignment['num_pos'] > 0, "Should have positive samples"
    print("✓ Task-Aligned Assigner test passed!")


def test_simple_assigner():
    """測試簡單分配器"""
    print("\n" + "="*60)
    print("Testing Simple Assigner")
    print("="*60)
    
    assigner = SimpleAssigner(
        num_classes=80,
        iou_threshold=0.5
    )
    
    # 模擬數據
    num_anchors = 100
    num_gt = 5
    
    pred_scores = torch.randn(num_anchors, 80)
    pred_bboxes = torch.randn(num_anchors, 4).abs()
    pred_bboxes[:, 2:] = torch.clamp(pred_bboxes[:, 2:], min=0.1)
    
    gt_bboxes = torch.randn(num_gt, 4).abs()
    gt_bboxes[:, 2:] = torch.clamp(gt_bboxes[:, 2:], min=0.5)
    
    gt_classes = torch.randint(0, 80, (num_gt,))
    fg_mask = torch.ones(num_anchors, dtype=torch.bool)
    
    # 執行分配
    assignment = assigner.assign(
        pred_scores, pred_bboxes, gt_bboxes, gt_classes, fg_mask
    )
    
    print(f"Simple assigner - Positive samples: {assignment['num_pos']}")
    print(f"Simple assigner - FG mask ratio: {assignment['fg_mask'].sum().item() / num_anchors:.2%}")
    
    assert assignment['assigned_labels'].shape == (num_anchors, 80)
    print("✓ Simple Assigner test passed!")


def test_full_pipeline():
    """測試完整管道"""
    print("\n" + "="*60)
    print("Testing Full Loss and Assignment Pipeline")
    print("="*60)
    
    # 初始化組件
    assigner = TaskAlignedAssigner(num_classes=80)
    loss_fn = CombinedLoss(use_focal=False)
    
    # 模擬批處理數據
    batch_size = 2
    num_anchors_per_sample = 100
    num_gt_per_sample = 3
    num_classes = 80
    
    # 批次數據
    pred_cls_batch = torch.randn(batch_size, num_anchors_per_sample, num_classes)
    pred_conf_batch = torch.randn(batch_size, num_anchors_per_sample, 1)
    pred_boxes_batch = torch.randn(batch_size, num_anchors_per_sample, 4).abs()
    pred_boxes_batch[:, :, 2:] = torch.clamp(pred_boxes_batch[:, :, 2:], min=0.1)
    
    total_loss = 0
    total_pos = 0
    
    for batch_idx in range(batch_size):
        print(f"\nProcessing batch {batch_idx + 1}/{batch_size}...")
        
        # 生成真實數據
        num_gt = torch.randint(1, num_gt_per_sample + 1, (1,)).item()
        gt_bboxes = torch.randn(num_gt, 4).abs()
        gt_bboxes[:, 2:] = torch.clamp(gt_bboxes[:, 2:], min=0.5)
        gt_classes = torch.randint(0, num_classes, (num_gt,))
        
        # 執行目標分配
        fg_mask = torch.ones(num_anchors_per_sample, dtype=torch.bool)
        assignment = assigner.assign(
            pred_cls_batch[batch_idx],
            pred_boxes_batch[batch_idx],
            gt_bboxes, gt_classes, fg_mask
        )
        
        # 計算損失
        loss_result = loss_fn(
            pred_cls_batch[batch_idx:batch_idx+1],
            pred_conf_batch[batch_idx:batch_idx+1],
            pred_boxes_batch[batch_idx:batch_idx+1],
            assignment['assigned_labels'].unsqueeze(0),
            assignment['fg_mask'].unsqueeze(0).unsqueeze(-1).float(),
            assignment['assigned_bboxes'].unsqueeze(0),
            mask=assignment['fg_mask']
        )
        
        batch_loss = loss_result['total_loss']
        batch_pos = assignment['num_pos']
        
        total_loss += batch_loss.item()
        total_pos += batch_pos
        
        print(f"  Batch loss: {batch_loss.item():.4f}")
        print(f"  Positive samples: {batch_pos}")
    
    avg_loss = total_loss / batch_size
    avg_pos = total_pos / batch_size
    
    print(f"\nAverage loss: {avg_loss:.4f}")
    print(f"Average positives per batch: {avg_pos:.1f}")
    print("✓ Full pipeline test passed!")


if __name__ == '__main__':
    print("\n" + "="*60)
    print("   Loss and Assignment Test Suite")
    print("="*60)
    
    test_bce_loss()
    test_giou_loss()
    test_focal_loss()
    test_combined_loss()
    test_task_aligned_assigner()
    test_simple_assigner()
    test_full_pipeline()
    
    print("\n" + "="*60)
    print("All tests completed successfully! ✓")
    print("="*60)
