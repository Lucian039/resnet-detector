"""
訓練腳本
主要的訓練執行入口
"""
import argparse
import sys
import os
import yaml
from pathlib import Path

# 添加專案路徑
sys.path.insert(0, os.path.abspath('.'))

from trainer import create_trainer


def load_config(config_file: str) -> dict:
    """
    載入配置文件
    
    Args:
        config_file: 配置 YAML 文件路徑
        
    Returns:
        配置字典
    """
    if not os.path.exists(config_file):
        raise FileNotFoundError(f"Config file not found: {config_file}")
    
    with open(config_file, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    
    return config


def main():
    """主訓練函數"""
    parser = argparse.ArgumentParser(description='ResNet Object Detection Training Script')
    parser.add_argument('--config', type=str, default='configs/train.yaml',
                       help='訓練配置文件路徑')
    parser.add_argument('--resume', type=str, default=None,
                       help='恢復訓練的檢查點路徑')
    parser.add_argument('--eval', action='store_true',
                       help='只進行評估，不訓練')
    
    args = parser.parse_args()
    
    # 載入配置
    print(f"載入配置: {args.config}")
    config = load_config(args.config)
    
    print("\n" + "=" * 60)
    print("訓練配置")
    print("=" * 60)
    for key, value in config.items():
        print(f"  {key}: {value}")
    print("=" * 60 + "\n")
    
    # 建立訓練器
    trainer = create_trainer(config)
    
    # 恢復檢查點
    if args.resume:
        print(f"恢復檢查點: {args.resume}")
        trainer.load_checkpoint(args.resume, load_optimizer=True)
    
    # 訓練或評估
    if args.eval:
        print("開始評估...")
        trainer.validate(epoch=0)
    else:
        print("開始訓練...")
        history = trainer.train()
        
        # 繪製學習曲線
        learning_curves_path = trainer.output_dir / 'learning_curves.png'
        trainer.plot_learning_curves(save_path=str(learning_curves_path))


if __name__ == '__main__':
    main()
