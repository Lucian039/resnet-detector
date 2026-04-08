"""
訓練器主類
完整的訓練循環實現
"""
import os
import sys
import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader
from typing import Dict, Optional, Tuple, List
import time
from pathlib import Path
import json

# 添加專案路徑
sys.path.insert(0, os.path.abspath('.'))

from utils.metrics import MetricsCalculator, AverageMeter, Timer
from utils.scheduler import build_scheduler, LRScheduler


class Trainer:
    """
    完整的訓練器類
    負責訓練循環、評估和檢查點保存
    """
    
    def __init__(self,
                 model: nn.Module,
                 optimizer: Optimizer,
                 criterion,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 num_epochs: int = 100,
                 num_classes: int = 80,
                 output_dir: str = 'outputs',
                 save_interval: int = 5):
        """
        初始化訓練器
        
        Args:
            model: 要訓練的模型
            optimizer: 優化器
            criterion: 損失函數
            train_loader: 訓練數據加載器
            val_loader: 驗證數據加載器（可選）
            device: 設備 ('cuda' 或 'cpu')
            num_epochs: 訓練的 epoch 數
            num_classes: 類別數
            output_dir: 輸出目錄
            save_interval: 保存檢查點的間隔 (epoch)
        """
        self.model = model.to(device)
        self.optimizer = optimizer
        self.criterion = criterion
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.num_epochs = num_epochs
        self.num_classes = num_classes
        self.output_dir = Path(output_dir)
        self.save_interval = save_interval
        
        # 創建輸出目錄
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 記錄
        self.history = {
            'train_loss': [],
            'train_lr': [],
            'val_loss': [],
            'val_mAP': [],
            'best_mAP': 0.0,
            'best_epoch': 0
        }
        
        self.scheduler: Optional[LRScheduler] = None
        self.logger = self._setup_logger()
    
    def _setup_logger(self):
        """設定日誌記錄器"""
        import logging
        
        log_file = self.output_dir / 'training.log'
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        return logging.getLogger(__name__)
    
    def set_scheduler(self,
                     scheduler_type: str = 'warmup_cosine',
                     **kwargs) -> LRScheduler:
        """
        設定學習率排程器
        
        Args:
            scheduler_type: 排程器類型
            **kwargs: 傳遞給排程器的參數
            
        Returns:
            LRScheduler 實例
        """
        scheduler = build_scheduler(
            self.optimizer,
            scheduler_type=scheduler_type,
            total_epochs=self.num_epochs,
            **kwargs
        )
        self.scheduler = scheduler
        self.logger.info(f"Set scheduler: {scheduler_type}")
        return scheduler
    
    def train_epoch(self, epoch: int) -> Dict[str, float]:
        """
        訓練一個 epoch
        
        Args:
            epoch: Epoch 編號（從 0 開始）
            
        Returns:
            包含指標的字典
        """
        self.model.train()
        
        loss_meter = AverageMeter('Loss')
        timer = Timer()
        
        for batch_idx, (images, batch_targets) in enumerate(self.train_loader):
            images = images.to(self.device)
            
            # 前向傳播
            with timer:
                outputs = self.model(images)
                loss = self.criterion(outputs, batch_targets)
            
            # 反向傳播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪（可選）
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # 優化器步進
            self.optimizer.step()
            
            # 更新計數器
            loss_meter.update(loss.item(), n=images.size(0))
            
            # 日誌
            if (batch_idx + 1) % 50 == 0:
                lr = self.optimizer.param_groups[0]['lr']
                self.logger.info(
                    f"Epoch [{epoch+1}/{self.num_epochs}] "
                    f"Batch [{batch_idx+1}/{len(self.train_loader)}] "
                    f"Loss: {loss_meter.avg:.6f} "
                    f"LR: {lr:.6f} "
                    f"Time: {timer.average_time:.4f}s"
                )
        
        # 更新學習率排程器
        if self.scheduler is not None:
            self.scheduler.step()
            current_lr = self.scheduler.base_lrs[0]
        else:
            current_lr = self.optimizer.param_groups[0]['lr']
        
        return {
            'loss': loss_meter.avg,
            'lr': current_lr
        }
    
    def validate(self, epoch: int) -> Dict[str, float]:
        """
        驗證一個 epoch
        
        Args:
            epoch: Epoch 編號
            
        Returns:
            包含評估指標的字典
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        
        loss_meter = AverageMeter('Val Loss')
        metrics = MetricsCalculator(self.num_classes, iou_threshold=0.5)
        
        with torch.no_grad():
            for batch_idx, (images, batch_targets) in enumerate(self.val_loader):
                images = images.to(self.device)
                
                # 前向傳播
                outputs = self.model(images)
                loss = self.criterion(outputs, batch_targets)
                loss_meter.update(loss.item(), n=images.size(0))
                
                # 評估（假設 outputs 已後處理）
                for pred_idx, (output, targets) in enumerate(zip(outputs, batch_targets)):
                    # 如果模型輸出需要後處理，在這裡進行
                    # predictions = postprocessor(output)
                    # metrics.add_predictions(predictions, image_id=batch_idx * len(images) + pred_idx)
                    # metrics.add_ground_truth(targets, image_id=batch_idx * len(images) + pred_idx)
                    pass
        
        # 計算 mAP
        mAP, details = metrics.compute_map()
        
        self.logger.info(
            f"Validation Epoch [{epoch+1}/{self.num_epochs}] "
            f"Loss: {loss_meter.avg:.6f} "
            f"mAP: {mAP:.4f}"
        )
        
        return {
            'val_loss': loss_meter.avg,
            'mAP': mAP,
            'details': details
        }
    
    def train(self) -> Dict:
        """
        完整的訓練循環
        
        Returns:
            訓練歷史字典
        """
        start_time = time.time()
        
        self.logger.info("=" * 60)
        self.logger.info("開始訓練")
        self.logger.info("=" * 60)
        self.logger.info(f"總 Epoch 數: {self.num_epochs}")
        self.logger.info(f"訓練集大小: {len(self.train_loader)}")
        if self.val_loader:
            self.logger.info(f"驗證集大小: {len(self.val_loader)}")
        
        for epoch in range(self.num_epochs):
            # 訓練
            train_metrics = self.train_epoch(epoch)
            self.history['train_loss'].append(train_metrics['loss'])
            self.history['train_lr'].append(train_metrics['lr'])
            
            # 驗證
            if (epoch + 1) % 5 == 0 and self.val_loader is not None:
                val_metrics = self.validate(epoch)
                if val_metrics:
                    self.history['val_loss'].append(val_metrics.get('val_loss', 0))
                    self.history['val_mAP'].append(val_metrics.get('mAP', 0))
                    
                    # 保存最佳模型
                    if val_metrics.get('mAP', 0) > self.history['best_mAP']:
                        self.history['best_mAP'] = val_metrics.get('mAP', 0)
                        self.history['best_epoch'] = epoch + 1
                        self._save_checkpoint(epoch, is_best=True)
            
            # 定期保存檢查點
            if (epoch + 1) % self.save_interval == 0:
                self._save_checkpoint(epoch)
        
        # 訓練結束
        total_time = time.time() - start_time
        self.logger.info("=" * 60)
        self.logger.info(f"訓練完成！總耗時: {total_time/3600:.2f} 小時")
        self.logger.info(f"最佳 mAP: {self.history['best_mAP']:.4f} (Epoch {self.history['best_epoch']})")
        self.logger.info("=" * 60)
        
        # 保存訓練歷史
        self._save_history()
        
        return self.history
    
    def _save_checkpoint(self, epoch: int, is_best: bool = False):
        """
        保存檢查點
        
        Args:
            epoch: Epoch 編號
            is_best: 是否為最佳模型
        """
        checkpoint = {
            'epoch': epoch + 1,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'history': self.history,
        }
        
        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()
        
        # 保存定期檢查點
        checkpoint_path = self.output_dir / f'checkpoint_epoch_{epoch+1:03d}.pt'
        torch.save(checkpoint, checkpoint_path)
        self.logger.info(f"Checkpoint saved: {checkpoint_path}")
        
        # 保存最佳模型
        if is_best:
            best_path = self.output_dir / 'best_model.pt'
            torch.save(checkpoint, best_path)
            self.logger.info(f"Best model saved: {best_path}")
    
    def _save_history(self):
        """保存訓練歷史為 JSON"""
        history_path = self.output_dir / 'history.json'
        
        # 將 tensor 轉換為 Python 數據型態
        history_to_save = {}
        for key, value in self.history.items():
            if isinstance(value, list):
                history_to_save[key] = [float(v) if isinstance(v, (torch.Tensor, float)) else v 
                                       for v in value]
            else:
                history_to_save[key] = value
        
        with open(history_path, 'w') as f:
            json.dump(history_to_save, f, indent=4)
        
        self.logger.info(f"History saved: {history_path}")
    
    def load_checkpoint(self, checkpoint_path: str, load_optimizer: bool = True):
        """
        載入檢查點
        
        Args:
            checkpoint_path: 檢查點文件路徑
            load_optimizer: 是否載入優化器狀態
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        if load_optimizer and 'optimizer_state_dict' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        if 'scheduler_state_dict' in checkpoint and self.scheduler is not None:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        if 'history' in checkpoint:
            self.history = checkpoint['history']
        
        self.logger.info(f"Checkpoint loaded: {checkpoint_path}")
    
    def get_learning_curves(self) -> Dict[str, List[float]]:
        """獲取學習曲線數據"""
        return {
            'train_loss': self.history['train_loss'],
            'train_lr': self.history['train_lr'],
            'val_loss': self.history['val_loss'],
            'val_mAP': self.history['val_mAP'],
        }
    
    def plot_learning_curves(self, save_path: Optional[str] = None):
        """
        繪製學習曲線
        
        Args:
            save_path: 保存圖表的路徑（可選）
        """
        import matplotlib.pyplot as plt
        
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        
        # 訓練損失
        if self.history['train_loss']:
            axes[0, 0].plot(self.history['train_loss'], label='Train Loss')
            axes[0, 0].set_xlabel('Epoch')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].set_title('Training Loss')
            axes[0, 0].legend()
            axes[0, 0].grid(True)
        
        # 學習率
        if self.history['train_lr']:
            axes[0, 1].plot(self.history['train_lr'], label='Learning Rate')
            axes[0, 1].set_xlabel('Epoch')
            axes[0, 1].set_ylabel('Learning Rate')
            axes[0, 1].set_title('Learning Rate Schedule')
            axes[0, 1].legend()
            axes[0, 1].grid(True)
        
        # 驗證損失
        if self.history['val_loss']:
            axes[1, 0].plot(self.history['val_loss'], label='Val Loss')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Loss')
            axes[1, 0].set_title('Validation Loss')
            axes[1, 0].legend()
            axes[1, 0].grid(True)
        
        # mAP
        if self.history['val_mAP']:
            axes[1, 1].plot(self.history['val_mAP'], label='mAP')
            axes[1, 1].set_xlabel('Epoch')
            axes[1, 1].set_ylabel('mAP')
            axes[1, 1].set_title('Validation mAP')
            axes[1, 1].legend()
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=100)
            self.logger.info(f"Learning curves saved: {save_path}")
        else:
            plt.show()


def create_trainer(config: Dict) -> Trainer:
    """
    工廠函數用來建立訓練器
    
    Args:
        config: 配置字典，包含所有訓練參數
        
    Returns:
        Trainer 實例
    """
    from models.backbone import build_backbone
    from models.neck import build_neck
    from models.head import build_head
    from models.loss import build_loss
    from data.datasets import DummyDataset
    from data.dataloader import DataLoaderFactory
    
    # 建立模型
    backbone, backbone_feat_dim = build_backbone(config.get('backbone', 'resnet50'))
    
    # Neck 的輸入維度是 Backbone 輸出維度，輸出維度配置指定
    neck_in_dim = backbone_feat_dim
    neck_out_dim = config.get('head_out_dim', 256)
    
    # 構建 Neck 配置字典
    neck_cfg = {
        'neck': config.get('neck', 'sppf'),
        'expand_ratio': config.get('expand_ratio', 0.5),
        'pooling_size': config.get('pooling_size', 5),
        'neck_act': config.get('neck_act', 'lrelu'),
        'neck_norm': config.get('neck_norm', 'BN')
    }
    neck = build_neck(neck_cfg, neck_in_dim, neck_out_dim)
    
    # Head 的輸入維度是 Neck 輸出維度
    head_in_dim = neck_out_dim
    head_out_dim = config.get('head_out_dim', 256)
    
    # 構建 Head 配置字典
    head_cfg = {
        'num_cls_head': config.get('num_cls_head', 2),
        'num_reg_head': config.get('num_reg_head', 2),
        'head_act': config.get('head_act', 'lrelu'),
        'head_norm': config.get('head_norm', 'BN'),
        'head_depthwise': config.get('head_depthwise', False)
    }
    head = build_head(head_cfg, head_in_dim, head_out_dim, config.get('num_classes', 80))
    
    # 簡單的端到端模型（實際應該是完整的檢測模型）
    class SimpleDetector(nn.Module):
        def __init__(self, backbone, neck, head):
            super().__init__()
            self.backbone = backbone
            self.neck = neck
            self.head = head
        
        def forward(self, x):
            features = self.backbone(x)
            features = self.neck(features)
            return self.head(features)
    
    model = SimpleDetector(backbone, neck, head)
    
    # 建立優化器
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=float(config.get('learning_rate', 0.01)),
        momentum=float(config.get('momentum', 0.937)),
        weight_decay=float(config.get('weight_decay', 5e-4))
    )
    
    # 建立損失函數
    criterion = build_loss()
    
    # 建立數據加載器
    train_dataset = DummyDataset(
        num_samples=config.get('train_samples', 100),
        image_size=(416, 416)
    )
    train_loader = DataLoaderFactory.create_train_dataloader(
        train_dataset,
        batch_size=config.get('batch_size', 32),
        num_workers=0
    )
    
    val_dataset = DummyDataset(
        num_samples=config.get('val_samples', 20),
        image_size=(416, 416)
    )
    val_loader = DataLoaderFactory.create_val_dataloader(
        val_dataset,
        batch_size=config.get('batch_size', 32),
        num_workers=0
    )
    
    # 建立訓練器
    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        criterion=criterion,
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=config.get('num_epochs', 100),
        num_classes=config.get('num_classes', 80),
        output_dir=config.get('output_dir', 'outputs')
    )
    
    # 設定排程器
    trainer.set_scheduler(
        scheduler_type=config.get('scheduler', 'warmup_cosine'),
        warmup_epochs=config.get('warmup_epochs', 5),
        min_lr=config.get('min_lr', 1e-6)
    )
    
    return trainer
