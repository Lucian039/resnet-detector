"""
損失函數和目標分配模塊
"""
from .losses import (
    BCELoss,
    GIoULoss,
    FocalLoss,
    CombinedLoss
)
from .assigner import TaskAlignedAssigner, SimpleAssigner

__all__ = [
    'BCELoss',
    'GIoULoss',
    'FocalLoss',
    'CombinedLoss',
    'TaskAlignedAssigner',
    'SimpleAssigner',
    'build_loss'
]


def build_loss():
    """
    工廠函數用來建立損失函數
    
    Returns:
        CombinedLoss 實例
    """
    return CombinedLoss(
        cls_loss_weight=1.0,
        conf_loss_weight=1.0,
        reg_loss_weight=2.0,
        use_focal=False
    )
