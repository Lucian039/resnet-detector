"""
模型測試與驗證腳本
"""
import torch
from models import build_backbone, build_neck, build_head


def test_backbone():
    """測試主幹網路"""
    print("=" * 50)
    print("Testing Backbone (ResNet50)")
    print("=" * 50)
    
    model_backbone, feat_dim = build_backbone(model_name='resnet50', pretrained=False)
    print(f"Backbone Feature Dimension: {feat_dim}")
    
    batch_size = 2
    image_channel = 3
    image_height = 512
    image_width = 512
    image = torch.randn(batch_size, image_channel, image_height, image_width)
    
    output = model_backbone(image)
    print(f"Input Shape: {image.shape}")
    print(f"Backbone Output Shape: {output.shape}")
    print()


def test_neck():
    """測試頸部網路"""
    print("=" * 50)
    print("Testing Neck (SPPF)")
    print("=" * 50)
    
    cfg = {
        'neck': 'sppf',
        'expand_ratio': 0.5,
        'pooling_size': 5,
        'neck_act': 'silu',
        'neck_norm': 'BN'
    }
    
    batch_size = 2
    feat_channel = 2048
    feat_height = 16
    feat_width = 16
    feature = torch.randn(batch_size, feat_channel, feat_height, feat_width)
    
    neck = build_neck(cfg, in_dim=feat_channel, out_dim=256)
    
    output = neck(feature)
    print(f"Input Shape: {feature.shape}")
    print(f"Neck Output Shape: {output.shape}")
    print()


def test_head():
    """測試檢測頭"""
    print("=" * 50)
    print("Testing Head (Decoupled Head)")
    print("=" * 50)
    
    cfg = {
        'num_cls_head': 2,
        'num_reg_head': 2,
        'head_act': 'silu',
        'head_norm': 'BN',
        'head_depthwise': False,
        'reg_max': 16,
    }
    
    batch_size = 2
    feat_channel = 256
    feat_height = 20
    feat_width = 20
    feature = torch.randn(batch_size, feat_channel, feat_height, feat_width)
    
    model_head = build_head(cfg=cfg, 
                            in_dim=feat_channel, 
                            out_dim=256, 
                            num_classes=80)
    
    cls_feat, reg_feat = model_head(feature)
    
    print(f"Input Shape: {feature.shape}")
    print(f"Classification Feature Shape: {cls_feat.shape}")
    print(f"Regression Feature Shape: {reg_feat.shape}")
    print()


def test_full_pipeline():
    """測試完整管道"""
    print("=" * 50)
    print("Testing Full Pipeline")
    print("=" * 50)
    
    # 配置
    cfg = {
        'neck': 'sppf',
        'expand_ratio': 0.5,
        'pooling_size': 5,
        'neck_act': 'silu',
        'neck_norm': 'BN',
        'num_cls_head': 2,
        'num_reg_head': 2,
        'head_act': 'silu',
        'head_norm': 'BN',
        'head_depthwise': False,
        'reg_max': 16,
    }
    
    # 構建模型
    backbone, feat_dim = build_backbone(model_name='resnet50', pretrained=False)
    neck = build_neck(cfg, in_dim=feat_dim, out_dim=256)
    head = build_head(cfg=cfg, in_dim=256, out_dim=256, num_classes=80)
    
    # 前向傳播
    batch_size = 2
    image = torch.randn(batch_size, 3, 512, 512)
    
    x = backbone(image)
    print(f"1. Input Image Shape: {image.shape}")
    print(f"   Backbone Output Shape: {x.shape}")
    
    x = neck(x)
    print(f"2. After Neck, Shape: {x.shape}")
    
    cls_feat, reg_feat = head(x)
    print(f"3. Classification Features Shape: {cls_feat.shape}")
    print(f"   Regression Features Shape: {reg_feat.shape}")
    print("\n✓ Full pipeline test passed!")
    print()


if __name__ == '__main__':
    print("\n" + "=" * 50)
    print("   ResNet Detection Model Test Suite")
    print("=" * 50 + "\n")
    
    test_backbone()
    test_neck()
    test_head()
    test_full_pipeline()
    
    print("=" * 50)
    print("All tests completed successfully! ✓")
    print("=" * 50)
