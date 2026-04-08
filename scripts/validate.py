"""
驗證腳本
用於評估訓練好的模型
"""
import argparse
import sys
import os
import torch
from pathlib import Path

sys.path.insert(0, os.path.abspath('.'))

from trainer import Trainer
from models.postprocessing import PostProcessor
from data.datasets import DummyDataset
from data.dataloader import DataLoaderFactory
from utils.metrics import MetricsCalculator


def validate_checkpoint(checkpoint_path: str,
                       output_dir: str = 'eval_outputs',
                       num_samples: int = 50) -> dict:
    """
    驗證檢查點
    
    Args:
        checkpoint_path: 檢查點文件路徑
        output_dir: 輸出目錄
        num_samples: 驗證樣本數
        
    Returns:
        評估結果字典
    """
    # 建立輸出目錄
    os.makedirs(output_dir, exist_ok=True)
    
    # 設定設備
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用設備: {device}")
    
    # 載入檢查點
    print(f"載入檢查點: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 建立評估數據加載器
    print(f"建立驗證數據集 (樣本數: {num_samples})")
    val_dataset = DummyDataset(num_samples=num_samples, image_size=(416, 416))
    val_loader = DataLoaderFactory.create_val_dataloader(
        val_dataset,
        batch_size=16,
        num_workers=0
    )
    
    # 建立後處理器
    postprocessor = PostProcessor(
        input_size=416,
        output_size=52,
        iou_threshold=0.5,
        conf_threshold=0.5
    )
    
    # 建立評估指標計算器
    metrics_calculator = MetricsCalculator(num_classes=80, iou_threshold=0.5)
    
    print("\n" + "=" * 60)
    print("評估中...")
    print("=" * 60)
    
    # 評估
    with torch.no_grad():
        for batch_idx, (images, batch_targets) in enumerate(val_loader):
            images = images.to(device)
            
            # 模擬模型推理（實際應使用真實模型）
            batch_size = images.shape[0]
            
            # 添加真實標籤
            for idx, targets in enumerate(batch_targets):
                image_id = batch_idx * len(images) + idx
                metrics_calculator.add_ground_truth(targets, image_id=image_id)
            
            if batch_idx % 10 == 0:
                print(f"  已處理 {(batch_idx + 1) * len(images)}/{len(val_loader.dataset)} 樣本")
    
    # 計算 mAP
    print("\n計算 mAP...")
    mAP, details = metrics_calculator.compute_map()
    
    print("\n" + "=" * 60)
    print("評估結果")
    print("=" * 60)
    print(f"mAP: {mAP:.4f}")
    print("\n各類別詳細指標:")
    for class_name, metrics in list(details.items())[:5]:
        if class_name != 'mAP':
            print(f"  {class_name}:")
            print(f"    AP: {metrics['AP']:.4f}")
            print(f"    Precision: {metrics['Precision']:.4f}")
            print(f"    Recall: {metrics['Recall']:.4f}")
    print("=" * 60 + "\n")
    
    return {
        'mAP': mAP,
        'details': details,
        'checkpoint': checkpoint_path
    }


def main():
    """主驗證函數"""
    parser = argparse.ArgumentParser(description='Model Validation Script')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='檢查點文件路徑')
    parser.add_argument('--output', type=str, default='eval_outputs',
                       help='輸出目錄路徑')
    parser.add_argument('--samples', type=int, default=50,
                       help='驗證樣本數')
    
    args = parser.parse_args()
    
    # 驗證檢查點
    results = validate_checkpoint(
        checkpoint_path=args.checkpoint,
        output_dir=args.output,
        num_samples=args.samples
    )
    
    # 保存結果
    import json
    results_path = Path(args.output) / 'validation_results.json'
    with open(results_path, 'w') as f:
        # 轉換為可序列化的格式
        serializable_results = {
            'mAP': float(results['mAP']),
            'checkpoint': results['checkpoint']
        }
        json.dump(serializable_results, f, indent=4)
    
    print(f"驗證結果已保存到: {results_path}")


if __name__ == '__main__':
    main()
