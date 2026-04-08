"""
學習率排程器模組
支持 Warmup、Cosine Annealing 等多種排程策略
"""
import math
from typing import List, Optional
from torch.optim import Optimizer


class LRScheduler:
    """基礎學習率排程器"""
    
    def __init__(self, optimizer: Optimizer, last_epoch: int = -1, verbose: bool = False):
        """
        初始化學習率排程器
        
        Args:
            optimizer: PyTorch 優化器
            last_epoch: 上一個 epoch 的編號
            verbose: 是否列印日誌
        """
        self.optimizer = optimizer
        self.last_epoch = last_epoch
        self.verbose = verbose
        
        # 初始化基礎學習率
        if last_epoch == -1:
            for group in optimizer.param_groups:
                group.setdefault('initial_lr', group['lr'])
        else:
            for i, group in enumerate(optimizer.param_groups):
                if 'initial_lr' not in group:
                    raise KeyError(f"param 'initial_lr' is not specified in param_groups[{i}]")
        
        self.base_lrs = [group['initial_lr'] for group in optimizer.param_groups]
    
    def get_lr(self) -> List[float]:
        """獲取當前學習率列表"""
        raise NotImplementedError
    
    def step(self, epoch: Optional[int] = None):
        """執行排程步進"""
        if epoch is None:
            epoch = self.last_epoch + 1
        self.last_epoch = epoch
        
        values = self.get_lr()
        for param_group, lr in zip(self.optimizer.param_groups, values):
            param_group['lr'] = lr
            if self.verbose:
                print(f"Epoch {epoch}: Learning rate = {lr:.6f}")
    
    def state_dict(self):
        """返回排程器的狀態字典"""
        return {'last_epoch': self.last_epoch}
    
    def load_state_dict(self, state_dict):
        """從狀態字典加載排程器狀態"""
        self.last_epoch = state_dict.get('last_epoch', -1)


class WarmupScheduler(LRScheduler):
    """
    Warmup 學習率排程器
    線性增加學習率直到達到目標值
    """
    
    def __init__(self, 
                 optimizer: Optimizer,
                 warmup_epochs: int = 5,
                 total_epochs: int = 100,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化 Warmup 排程器
        
        Args:
            optimizer: 優化器
            warmup_epochs: Warmup 持續的 epoch 數
            total_epochs: 總 epoch 數
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        if self.last_epoch < self.warmup_epochs:
            # 線性 warmup
            progress = self.last_epoch / self.warmup_epochs
            return [base_lr * progress for base_lr in self.base_lrs]
        else:
            return self.base_lrs


class CosineAnnealingScheduler(LRScheduler):
    """
    Cosine Annealing 學習率排程器
    使用餘弦函數衰減學習率
    """
    
    def __init__(self,
                 optimizer: Optimizer,
                 total_epochs: int = 100,
                 min_lr: float = 1e-6,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化 Cosine Annealing 排程器
        
        Args:
            optimizer: 優化器
            total_epochs: 總 epoch 數
            min_lr: 最小學習率
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        progress = self.last_epoch / self.total_epochs
        # Cosine annealing: min_lr + 0.5 * (base_lr - min_lr) * (1 + cos(pi * progress))
        return [
            self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
            for base_lr in self.base_lrs
        ]


class WarmupCosineScheduler(LRScheduler):
    """
    Warmup + Cosine Annealing 組合排程器
    先進行線性 warmup，然後使用餘弦衰減
    """
    
    def __init__(self,
                 optimizer: Optimizer,
                 warmup_epochs: int = 5,
                 total_epochs: int = 100,
                 min_lr: float = 1e-6,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化 Warmup + Cosine 排程器
        
        Args:
            optimizer: 優化器
            warmup_epochs: Warmup epoch 數
            total_epochs: 總 epoch 數
            min_lr: 最小學習率
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.warmup_epochs = warmup_epochs
        self.total_epochs = total_epochs
        self.min_lr = min_lr
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        if self.last_epoch < self.warmup_epochs:
            # 線性 warmup
            progress = self.last_epoch / self.warmup_epochs
            return [base_lr * progress for base_lr in self.base_lrs]
        else:
            # Cosine annealing
            progress = (self.last_epoch - self.warmup_epochs) / (self.total_epochs - self.warmup_epochs)
            return [
                self.min_lr + 0.5 * (base_lr - self.min_lr) * (1 + math.cos(math.pi * progress))
                for base_lr in self.base_lrs
            ]


class MultiStepScheduler(LRScheduler):
    """
    多步驟學習率衰減排程器
    在指定 epoch 處乘以衰減因子
    """
    
    def __init__(self,
                 optimizer: Optimizer,
                 milestones: List[int],
                 gamma: float = 0.1,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化多步驟排程器
        
        Args:
            optimizer: 優化器
            milestones: 衰減發生的 epoch 列表
            gamma: 衰減因子
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.milestones = milestones
        self.gamma = gamma
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        factor = 1.0
        for milestone in self.milestones:
            if self.last_epoch >= milestone:
                factor *= self.gamma
        return [base_lr * factor for base_lr in self.base_lrs]


class WarmupMultiStepScheduler(LRScheduler):
    """
    Warmup + 多步驟衰減組合排程器
    """
    
    def __init__(self,
                 optimizer: Optimizer,
                 warmup_epochs: int = 5,
                 milestones: Optional[List[int]] = None,
                 gamma: float = 0.1,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化 Warmup + MultiStep 排程器
        
        Args:
            optimizer: 優化器
            warmup_epochs: Warmup epoch 數
            milestones: 衰減發生的 epoch
            gamma: 衰減因子
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.warmup_epochs = warmup_epochs
        self.milestones = milestones or [30, 60, 90]
        self.gamma = gamma
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        if self.last_epoch < self.warmup_epochs:
            # 線性 warmup
            progress = self.last_epoch / self.warmup_epochs
            return [base_lr * progress for base_lr in self.base_lrs]
        else:
            # MultiStep 衰減
            factor = 1.0
            for milestone in self.milestones:
                if self.last_epoch >= milestone:
                    factor *= self.gamma
            return [base_lr * factor for base_lr in self.base_lrs]


class ExponentialScheduler(LRScheduler):
    """
    指數衰減學習率排程器
    """
    
    def __init__(self,
                 optimizer: Optimizer,
                 gamma: float = 0.99,
                 last_epoch: int = -1,
                 verbose: bool = False):
        """
        初始化指數衰減排程器
        
        Args:
            optimizer: 優化器
            gamma: 衰減因子 (每 epoch 乘以 gamma)
            last_epoch: 上一個 epoch
            verbose: 是否列印日誌
        """
        self.gamma = gamma
        super().__init__(optimizer, last_epoch, verbose)
    
    def get_lr(self) -> List[float]:
        """計算當前學習率"""
        factor = self.gamma ** self.last_epoch
        return [base_lr * factor for base_lr in self.base_lrs]


def build_scheduler(optimizer: Optimizer,
                    scheduler_type: str = 'warmup_cosine',
                    **kwargs) -> LRScheduler:
    """
    工廠函數用來快速建立排程器
    
    Args:
        optimizer: 優化器
        scheduler_type: 排程器類型
            - 'warmup': 純 warmup
            - 'cosine': 純 cosine annealing
            - 'warmup_cosine': warmup + cosine (推薦)
            - 'multistep': 多步驟衰減
            - 'warmup_multistep': warmup + multistep
            - 'exponential': 指數衰減
        **kwargs: 傳遞給排程器的其他參數
            
    Returns:
        LRScheduler 實例
    """
    schedulers = {
        'warmup': WarmupScheduler,
        'cosine': CosineAnnealingScheduler,
        'warmup_cosine': WarmupCosineScheduler,
        'multistep': MultiStepScheduler,
        'warmup_multistep': WarmupMultiStepScheduler,
        'exponential': ExponentialScheduler,
    }
    
    if scheduler_type not in schedulers:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    scheduler_class = schedulers[scheduler_type]
    return scheduler_class(optimizer, **kwargs)
