"""
訓練流程集成測試
測試完整的訓練和評估循環
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import tempfile
from pathlib import Path

from trainer import create_trainer
from utils.scheduler import (
    WarmupScheduler, CosineAnnealingScheduler,
    WarmupCosineScheduler, MultiStepScheduler, build_scheduler
)
from utils.metrics import MetricsCalculator, AverageMeter, ConfusionMatrix, Timer


def test_schedulers():
    """測試學習率排程器"""
    print("=" * 60)
    print("測試 1: 學習率排程器")
    print("=" * 60)
    
    model = torch.nn.Linear(10, 10)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    
    print("\n✓ 測試 Warmup 排程器")
    scheduler = WarmupScheduler(optimizer, warmup_epochs=5, total_epochs=20)
    lrs = []
    for epoch in range(20):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]['lr'])
    
    assert lrs[0] < lrs[4], "Warmup 應該線性增加"
    assert abs(lrs[4] - 0.08) < 0.01, "Warmup 第 5 個 epoch 應接近 0.08"
    print(f"  Warmup 學習率: {lrs[:6]}")
    
    # 重新設定
    optimizer.param_groups[0]['lr'] = 0.1
    scheduler = CosineAnnealingScheduler(optimizer, total_epochs=20, min_lr=1e-6)
    lrs = []
    for epoch in range(20):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]['lr'])
    
    print("\n✓ 測試 Cosine Annealing 排程器")
    assert lrs[0] > lrs[-1], "Cosine 應該衰減"
    print(f"  Cosine 學習率 (首/末): {lrs[0]:.6f} -> {lrs[-1]:.6f}")
    
    # 重新設定
    optimizer.param_groups[0]['lr'] = 0.1
    scheduler = WarmupCosineScheduler(optimizer, warmup_epochs=5, total_epochs=20)
    lrs = []
    for epoch in range(20):
        scheduler.step()
        lrs.append(optimizer.param_groups[0]['lr'])
    
    print("\n✓ 測試 Warmup + Cosine 組合排程器")
    assert lrs[0] < lrs[5], "前 5 個 epoch 應該增加"
    assert lrs[5] > lrs[19], "後期應該衰減"
    print(f"  Warmup+Cosine 學習率: {lrs[0]:.6f} -> {lrs[5]:.6f} -> {lrs[19]:.6f}")
    
    # 測試工廠函數
    print("\n✓ 測試排程器工廠函數")
    optimizer.param_groups[0]['lr'] = 0.1
    scheduler = build_scheduler(optimizer, 'multistep', milestones=[5, 15], gamma=0.1)
    print(f"  工廠函數創建成功: {type(scheduler).__name__}")
    
    print("\n✓ 學習率排程器測試通過")


def test_metrics():
    """測試評估指標"""
    print("\n" + "=" * 60)
    print("測試 2: 評估指標")
    print("=" * 60)
    
    # 測試平均計數器
    print("\n✓ 測試 AverageMeter")
    meter = AverageMeter('Loss')
    meter.update(0.5, n=10)
    meter.update(0.3, n=10)
    assert abs(meter.avg - 0.4) < 0.001, "平均值計算錯誤"
    print(f"  {meter}")
    
    # 測試混淆矩陣
    print("\n✓ 測試 ConfusionMatrix")
    cm = ConfusionMatrix(num_classes=3)
    predictions = [0, 1, 2, 0, 1]
    targets = [0, 1, 1, 0, 1]
    cm.update(predictions, targets)
    metrics = cm.get_metrics()
    print(f"  準確度: {metrics['Accuracy']:.4f}")
    
    # 測試計時器
    print("\n✓ 測試 Timer")
    timer = Timer()
    with timer:
        sum(range(1000000))
    print(f"  {timer}")
    
    # 測試 mAP 計算
    print("\n✓ 測試 MetricsCalculator (mAP)")
    metrics_calc = MetricsCalculator(num_classes=3)
    
    # 添加預測
    predictions = {
        'boxes': torch.tensor([[10, 10, 50, 50]], dtype=torch.float32),
        'scores': torch.tensor([0.95], dtype=torch.float32),
        'class_ids': torch.tensor([0], dtype=torch.long)
    }
    metrics_calc.add_predictions(predictions, image_id=0)
    
    # 添加真實標籤
    targets = [
        {'class': 0, 'bbox': [30, 30, 30, 30]}  # 中心格式
    ]
    metrics_calc.add_ground_truth(targets, image_id=0)
    
    mAP, details = metrics_calc.compute_map()
    print(f"  mAP: {mAP:.4f}")
    print(f"  詳細指標數: {len(details)}")
    
    print("\n✓ 評估指標測試通過")


def test_trainer_creation():
    """測試訓練器創建"""
    print("\n" + "=" * 60)
    print("測試 3: 訓練器創建")
    print("=" * 60)
    
    config = {
        'backbone': 'resnet18',
        'learning_rate': 0.01,
        'momentum': 0.937,
        'weight_decay': 5e-4,
        'batch_size': 8,
        'num_epochs': 5,
        'num_classes': 80,
        'train_samples': 20,
        'val_samples': 10,
        'output_dir': tempfile.gettempdir(),
        'scheduler': 'warmup_cosine',
        'warmup_epochs': 2,
        'min_lr': 1e-6,
    }
    
    print("\n✓ 創建訓練器...")
    trainer = create_trainer(config)
    print(f"  模型: {type(trainer.model).__name__}")
    print(f"  優化器: {type(trainer.optimizer).__name__}")
    print(f"  排程器: {type(trainer.scheduler).__name__}")
    print(f"  訓練集大小: {len(trainer.train_loader)}")
    print(f"  驗證集大小: {len(trainer.val_loader)}")
    
    print("\n✓ 訓練器創建測試通過")


def test_training_epoch():
    """測試單個訓練 epoch"""
    print("\n" + "=" * 60)
    print("測試 4: 單個訓練 Epoch")
    print("=" * 60)
    
    config = {
        'backbone': 'resnet18',
        'learning_rate': 0.01,
        'batch_size': 8,
        'num_epochs': 3,
        'train_samples': 16,
        'val_samples': 8,
        'output_dir': tempfile.gettempdir(),
        'scheduler': 'warmup_cosine',
        'num_classes': 80,
    }
    
    print("\n✓ 創建訓練器並執行 1 個 epoch...")
    trainer = create_trainer(config)
    
    train_metrics = trainer.train_epoch(epoch=0)
    print(f"  訓練損失: {train_metrics['loss']:.6f}")
    print(f"  學習率: {train_metrics['lr']:.6f}")
    
    assert 'loss' in train_metrics, "訓練指標缺少 loss"
    assert 'lr' in train_metrics, "訓練指標缺少 lr"
    
    print("\n✓ 訓練 Epoch 測試通過")


def test_checkpoint_save_load():
    """測試檢查點保存和加載"""
    print("\n" + "=" * 60)
    print("測試 5: 檢查點保存和加載")
    print("=" * 60)
    
    config = {
        'backbone': 'resnet18',
        'learning_rate': 0.01,
        'batch_size': 8,
        'num_epochs': 3,
        'train_samples': 16,
        'val_samples': 8,
        'num_classes': 80,
    }
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config['output_dir'] = tmpdir
        
        print("\n✓ 創建訓練器...")
        trainer = create_trainer(config)
        
        print("✓ 保存檢查點...")
        trainer._save_checkpoint(epoch=0)
        
        # 檢查文件是否存在
        checkpoint_path = Path(tmpdir) / 'checkpoint_epoch_001.pt'
        assert checkpoint_path.exists(), "檢查點文件不存在"
        print(f"  檢查點已保存: {checkpoint_path}")
        
        print("✓ 載入檢查點...")
        trainer.load_checkpoint(str(checkpoint_path), load_optimizer=True)
        print("  檢查點已載入")
        
        # 檢查歷史是否恢復
        assert trainer.history is not None, "歷史未恢復"
        print("  歷史已恢復")
    
    print("\n✓ 檢查點測試通過")


def test_learning_curves():
    """測試學習曲線生成"""
    print("\n" + "=" * 60)
    print("測試 6: 學習曲線生成")
    print("=" * 60)
    
    config = {
        'backbone': 'resnet18',
        'learning_rate': 0.01,
        'batch_size': 8,
        'num_epochs': 3,
        'train_samples': 16,
        'val_samples': 8,
        'num_classes': 80,
    }
    
    with tempfile.TemporaryDirectory() as tmpdir:
        config['output_dir'] = tmpdir
        
        print("\n✓ 創建訓練器...")
        trainer = create_trainer(config)
        
        # 模擬訓練歷史
        trainer.history['train_loss'] = [0.5, 0.3, 0.2]
        trainer.history['train_lr'] = [0.001, 0.005, 0.01]
        trainer.history['val_loss'] = [0.5, 0.3]
        trainer.history['val_mAP'] = [0.2, 0.35]
        
        print("✓ 獲取學習曲線數據...")
        curves = trainer.get_learning_curves()
        print(f"  訓練損失: {curves['train_loss']}")
        print(f"  學習率: {curves['train_lr']}")
        
        print("✓ 繪製學習曲線...")
        learning_curves_path = Path(tmpdir) / 'learning_curves.png'
        trainer.plot_learning_curves(save_path=str(learning_curves_path))
        
        # 檢查圖表是否生成
        assert learning_curves_path.exists(), "學習曲線圖表未生成"
        print(f"  學習曲線已保存: {learning_curves_path}")
    
    print("\n✓ 學習曲線測試通過")


def run_all_tests():
    """運行所有集成測試"""
    print("\n")
    print("*" * 60)
    print("訓練流程集成測試")
    print("*" * 60)
    
    try:
        test_schedulers()
        test_metrics()
        test_trainer_creation()
        test_training_epoch()
        test_checkpoint_save_load()
        test_learning_curves()
        
        print("\n" + "*" * 60)
        print("✓ 所有集成測試通過！")
        print("*" * 60 + "\n")
        
        return True
        
    except Exception as e:
        print(f"\n✗ 測試失敗: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == '__main__':
    success = run_all_tests()
    exit(0 if success else 1)
