"""
訓練演示 - 展示單個 Batch 的完整訓練流程
"""
import torch
import sys
sys.path.insert(0, '.')

from trainer import create_trainer
import yaml

# 加載配置
with open('configs/train.yaml', 'r', encoding='utf-8') as f:
    config = yaml.safe_load(f)

print("\n" + "="*80)
print("ResNet 物體檢測 - 單 Batch 訓練演示")
print("="*80)

# 建立模型
print("\n[1] 建立模型架構...")
trainer = create_trainer(config)
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
trainer.model.to(device)
trainer.device = device

print(f"✓ 模型建立成功")
print(f"  - 主幹網路 (Backbone): ResNet-50")
print(f"  - 頸部網路 (Neck): SPPF")
print(f"  - 檢測頭 (Head): DecoupledHead")
print(f"  - 訓練設備: {device}")
print(f"  - 模型參數數: {sum(p.numel() for p in trainer.model.parameters()):,}")

# 訓練模式
trainer.model.train()

print("\n[2] 從訓練集提取 1 個 Batch...")
for batch_idx, (images, targets) in enumerate(trainer.train_loader):
    print(f"✓ 成功加載 Batch:")
    print(f"  - 圖片數量: {images.shape[0]}")
    print(f"  - 圖片尺寸: {images.shape[2:]} (HxW)")
    print(f"  - 圖片格式: RGB 歸一化 (均值/標準差)")
    print(f"  - 圖片數據範圍: [{images.min().item():.3f}, {images.max().item():.3f}]")
    
    images = images.to(device)
    
    print("\n[3] 執行前向傳播...")
    outputs = trainer.model(images)
    print(f"✓ 前向傳播成功:")
    print(f"  - 輸出類型: {type(outputs)}")
    if isinstance(outputs, tuple):
        print(f"  - 分類 logits 形狀: {outputs[0].shape}")
        print(f"  - 迴歸特徵形狀: {outputs[1].shape}")
    
    print("\n[4] 計算損失函數...")
    loss = trainer.criterion(outputs, targets)
    if isinstance(loss, dict):
        loss_value = loss['total_loss'].item()
    else:
        loss_value = loss.item()
    print(f"✓ 損失計算成功: {loss_value:.6f}")
    
    print("\n[5] 執行反向傳播...")
    trainer.optimizer.zero_grad()
    if isinstance(loss, dict):
        loss['total_loss'].backward()
    else:
        loss.backward()
    print(f"✓ 反向傳播成功")
    
    # 計算梯度統計
    total_grad_norm = 0.0
    param_count = 0
    for param in trainer.model.parameters():
        if param.grad is not None:
            total_grad_norm += param.grad.data.norm(2).item() ** 2
            param_count += 1
    
    grad_norm = (total_grad_norm ** 0.5) if param_count > 0 else 0
    print(f"  - 梯度 L2 範數: {grad_norm:.6f}")
    
    print("\n[6] 執行優化器步進...")
    trainer.optimizer.step()
    print(f"✓ 優化器步進成功")
    print(f"  - 學習率: {trainer.optimizer.param_groups[0]['lr']:.6f}")
    print(f"  - 動量: {trainer.optimizer.param_groups[0]['momentum']:.6f}")
    print(f"  - 權重衰減: {trainer.optimizer.param_groups[0]['weight_decay']:.6f}")
    
    break  # 只處理第一個 Batch

print("\n" + "="*80)
print("✓ 訓練演示完成！")
print("="*80)
print("\n訓練流程驗證結果：")
print("  ✓ 數據加載: 成功")
print("  ✓ 前向傳播: 成功")
print("  ✓ 損失計算: 成功")
print("  ✓ 反向傳播: 成功")
print("  ✓ 優化器步進: 成功")
print("\n系統已準備好進行完整訓練！")
print("運行命令: python train.py --config configs/train.yaml\n")
