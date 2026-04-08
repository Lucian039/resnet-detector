"""
快速訓練腳本 - 單個 Batch 訓練測試
用於驗證訓練流程是否正常工作
"""
import torch
import yaml
import sys
import os
from pathlib import Path
import logging

# 添加專案路徑
sys.path.insert(0, os.path.abspath('.'))

from trainer import create_trainer


# 配置日誌
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_config(config_file: str = 'configs/train.yaml') -> dict:
    """加載配置文件"""
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"配置文件未找到: {config_file}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def quick_train_batch(config: dict, num_batches: int = 1):
    """
    快速訓練單個或多個 Batch
    
    Args:
        config: 訓練配置字典
        num_batches: 訓練的批次數量
    """
    print("\n" + "=" * 80)
    print("快速訓練 - 單個 Batch 測試")
    print("=" * 80 + "\n")
    
    # 建立訓練器
    logger.info("正在建立訓練器...")
    trainer = create_trainer(config)
    
    # 移至 GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    trainer.model.to(device)
    trainer.device = device
    
    logger.info(f"訓練設備: {device}")
    logger.info(f"\n模型架構:")
    logger.info(f"  Backbone: {trainer.model.backbone.__class__.__name__}")
    logger.info(f"  Neck: {trainer.model.neck.__class__.__name__}")
    logger.info(f"  Head: {trainer.model.head.__class__.__name__}")
    logger.info(f"\n優化器: {trainer.optimizer.__class__.__name__}")
    logger.info(f"損失函數: {trainer.criterion.__class__.__name__}")
    
    # 訓練模式
    trainer.model.train()
    
    print("\n" + "-" * 80)
    print(f"訓練 {num_batches} 個批次...")
    print("-" * 80 + "\n")
    
    total_loss = 0.0
    batch_count = 0
    
    try:
        for batch_idx, (images, targets) in enumerate(trainer.train_loader):
            if batch_idx >= num_batches:
                break
            
            batch_count += 1
            images = images.to(device)
            
            # 顯示圖片信息
            logger.info(f"\n批次 {batch_idx + 1}:")
            logger.info(f"  圖片形狀: {images.shape}")
            logger.info(f"  圖片數據範圍: [{images.min().item():.3f}, {images.max().item():.3f}]")
            
            # 前向傳播
            logger.info("  執行前向傳播...")
            outputs = trainer.model(images)
            
            logger.info(f"  模型輸出類型: {type(outputs)}")
            if isinstance(outputs, tuple):
                logger.info(f"  輸出 1 - 分類 logits 形狀: {outputs[0].shape}")
                logger.info(f"  輸出 2 - 迴歸特徵形狀: {outputs[1].shape}")
            else:
                logger.info(f"  輸出形狀: {outputs.shape}")
            
            # 計算損失
            logger.info("  計算損失...")
            loss = trainer.criterion(outputs, targets)
            
            if isinstance(loss, dict):
                total_loss_value = loss['total_loss'].item()
            else:
                total_loss_value = loss.item()
            
            logger.info(f"  損失值: {total_loss_value:.6f}")
            if isinstance(loss, dict):
                logger.info(f"    - 分類損失: {loss.get('cls_loss', 0)}")
                logger.info(f"    - 置信度損失: {loss.get('conf_loss', 0)}")
                logger.info(f"    - 迴歸損失: {loss.get('reg_loss', 0)}")
            
            # 反向傳播
            logger.info("  執行反向傳播...")
            trainer.optimizer.zero_grad()
            
            if isinstance(loss, dict):
                loss['total_loss'].backward()
            else:
                loss.backward()
            
            # 梯度統計
            total_grad = 0.0
            grad_count = 0
            for param in trainer.model.parameters():
                if param.grad is not None:
                    total_grad += param.grad.abs().sum().item()
                    grad_count += 1
            
            avg_grad = total_grad / grad_count if grad_count > 0 else 0
            logger.info(f"  梯度平均值: {avg_grad:.6f}")
            
            # 優化器步進
            logger.info("  執行優化器步進...")
            trainer.optimizer.step()
            
            # 學習率
            current_lr = trainer.optimizer.param_groups[0]['lr']
            logger.info(f"  當前學習率: {current_lr:.6f}")
            
            total_loss += total_loss_value
    
    except Exception as e:
        logger.error(f"訓練過程中發生錯誤: {e}", exc_info=True)
        return False
    
    # 統計信息
    print("\n" + "-" * 80)
    print("訓練完成")
    print("-" * 80)
    print(f"✓ 訓練批次數: {batch_count}")
    print(f"✓ 平均損失: {total_loss / batch_count:.6f}")
    print(f"✓ 設備: {device}")
    print(f"✓ 模型參數數量: {sum(p.numel() for p in trainer.model.parameters()):,}")
    print(f"✓ 可訓練參數數量: {sum(p.numel() for p in trainer.model.parameters() if p.requires_grad):,}")
    
    print("\n✓ 訓練流程驗證成功！")
    print("=" * 80 + "\n")
    
    return True


def main():
    """主函數"""
    import argparse
    
    parser = argparse.ArgumentParser(description='快速訓練單個 Batch 測試')
    parser.add_argument('--config', type=str, default='configs/train.yaml',
                       help='訓練配置文件路徑')
    parser.add_argument('--batches', type=int, default=1,
                       help='訓練的批次數量')
    
    args = parser.parse_args()
    
    # 載入配置
    logger.info(f"載入配置: {args.config}")
    config = load_config(args.config)
    
    print("\n" + "=" * 80)
    print("配置參數")
    print("=" * 80)
    for key, value in config.items():
        if not isinstance(value, dict):
            print(f"  {key}: {value}")
    print("=" * 80 + "\n")
    
    # 執行快速訓練
    success = quick_train_batch(config, num_batches=args.batches)
    
    return 0 if success else 1


if __name__ == '__main__':
    exit_code = main()
    sys.exit(exit_code)
