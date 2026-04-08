"""
後處理模組測試
測試座標解碼、NMS 和完整後處理流程
"""
import sys
import os
sys.path.insert(0, os.path.abspath('.'))

import torch
import numpy as np
from models.postprocessing import (
    Decoder,
    NMSProcessor,
    SoftNMS,
    PostProcessor,
    decode_predictions,
    apply_nms,
)


def test_decoder_basic():
    """測試基本座標解碼"""
    print("=" * 60)
    print("測試 1: 基本座標解碼")
    print("=" * 60)
    
    decoder = Decoder(input_size=416, output_size=416)
    
    # 創建模擬預測 (cx, cy, w, h, conf, class_id)
    predictions = torch.tensor([
        [208.0, 208.0, 100.0, 100.0, 0.95, 1.0],  # 中心在 (208, 208)
        [100.0, 100.0, 50.0, 50.0, 0.85, 2.0],    # 中心在 (100, 100)
    ], dtype=torch.float32)
    
    # 解碼
    decoded = decoder.decode(predictions, stride=1)
    
    print(f"✓ 原始預測 (cx, cy, w, h):")
    print(f"  {predictions[0, :4].tolist()}")
    
    print(f"\n✓ 解碼後 (x1, y1, x2, y2):")
    print(f"  {decoded[0, :4].tolist()}")
    
    # 驗證解碼
    cx, cy, w, h = predictions[0, :4]
    expected_x1 = cx - w / 2
    expected_y1 = cy - h / 2
    expected_x2 = cx + w / 2
    expected_y2 = cy + h / 2
    
    assert torch.allclose(decoded[0, 0], expected_x1), f"x1 mismatch"
    assert torch.allclose(decoded[0, 1], expected_y1), f"y1 mismatch"
    assert torch.allclose(decoded[0, 2], expected_x2), f"x2 mismatch"
    assert torch.allclose(decoded[0, 3], expected_y2), f"y2 mismatch"
    
    print(f"\n✓ 座標解碼測試通過")


def test_decoder_with_stride():
    """測試不同步長的解碼"""
    print("\n" + "=" * 60)
    print("測試 2: 不同步長的解碼")
    print("=" * 60)
    
    decoder = Decoder(input_size=416, output_size=52)  # 步長為 8
    
    predictions = torch.tensor([
        [26.0, 26.0, 10.0, 10.0, 0.9, 0.0],  # 特徵圖座標
    ], dtype=torch.float32)
    
    # 步長 8
    # 中心 (26, 26) -> 原始座標 (26*8, 26*8) = (208, 208)
    # 框大小 (10, 10) -> 原始座標 (10*8, 10*8) = (80, 80)
    # x1 = 208 - 80/2 = 208 - 40 = 168
    # x2 = 208 + 80/2 = 208 + 40 = 248
    decoded_stride8 = decoder.decode(predictions, stride=8)
    print(f"✓ 步長 8 解碼結果: {decoded_stride8[0, :4].tolist()}")
    
    # 驗證縮放
    expected_x1 = 26 * 8 - (10 * 8) / 2  # 168
    assert torch.allclose(decoded_stride8[0, 0], torch.tensor(expected_x1), atol=0.1), "縮放不正確"
    
    print(f"✓ 步長解碼測試通過")


def test_decoder_clipping():
    """測試邊界夾緊"""
    print("\n" + "=" * 60)
    print("測試 3: 邊界夾緊")
    print("=" * 60)
    
    decoder = Decoder(input_size=416, output_size=416)
    
    # 創建超出邊界的預測
    predictions = torch.tensor([
        [10.0, 10.0, 30.0, 30.0, 0.9, 0.0],  # 會超出左上角邊界
        [400.0, 400.0, 50.0, 50.0, 0.85, 1.0],  # 會超出右下角邊界
    ], dtype=torch.float32)
    
    image_sizes = [(416, 416)]
    decoded = decoder.decode(predictions, image_sizes=image_sizes, stride=1)
    
    print(f"✓ 預測 1 (可能超界):")
    print(f"  原始: {predictions[0, :4].tolist()}")
    print(f"  夾緊後: {decoded[0, :4].tolist()}")
    
    # 驗證夾緊
    assert (decoded[:, 0] >= 0).all() and (decoded[:, 0] <= 416).all(), "x1 超出邊界"
    assert (decoded[:, 1] >= 0).all() and (decoded[:, 1] <= 416).all(), "y1 超出邊界"
    assert (decoded[:, 2] >= 0).all() and (decoded[:, 2] <= 416).all(), "x2 超出邊界"
    assert (decoded[:, 3] >= 0).all() and (decoded[:, 3] <= 416).all(), "y2 超出邊界"
    
    print(f"\n✓ 邊界夾緊測試通過")


def test_nms_basic():
    """測試基本 NMS"""
    print("\n" + "=" * 60)
    print("測試 4: 基本 NMS")
    print("=" * 60)
    
    nms = NMSProcessor(iou_threshold=0.5, conf_threshold=0.5)
    
    # 創建有重疊的檢測
    # 框 1 和框 2 重疊，框 2 置信度低
    detections = torch.tensor([
        [100.0, 100.0, 200.0, 200.0, 0.9, 0.0],  # 高置信度
        [110.0, 110.0, 210.0, 210.0, 0.7, 0.0],  # 低置信度，重疊
        [300.0, 300.0, 400.0, 400.0, 0.85, 1.0],  # 不同位置，另一個類別
    ], dtype=torch.float32)
    
    result = nms.process(detections)
    
    print(f"✓ 輸入檢測數: {detections.shape[0]}")
    print(f"✓ 輸出檢測數: {result.shape[0]}")
    print(f"✓ 保留的置信度: {result[:, 4].tolist()}")
    
    # 應該保留高置信度的框
    assert result.shape[0] >= 2, "應該至少保留 2 個檢測"
    assert result[0, 4] > 0.8, "高置信度框應該被保留"
    
    print(f"\n✓ 基本 NMS 測試通過")


def test_nms_multi_class():
    """測試多類別 NMS"""
    print("\n" + "=" * 60)
    print("測試 5: 多類別 NMS")
    print("=" * 60)
    
    nms = NMSProcessor(iou_threshold=0.5, conf_threshold=0.3)
    
    # 不同類別的重疊框
    detections = torch.tensor([
        [100.0, 100.0, 200.0, 200.0, 0.9, 0.0],  # 類別 0，高置信度
        [110.0, 110.0, 210.0, 210.0, 0.85, 0.0],  # 類別 0，重疊
        [110.0, 110.0, 210.0, 210.0, 0.8, 1.0],  # 類別 1，相同位置但不同類別
    ], dtype=torch.float32)
    
    result = nms.process(detections)
    
    print(f"✓ 輸入檢測數: {detections.shape[0]}")
    print(f"✓ 輸出檢測數: {result.shape[0]}")
    print(f"✓ 輸出類別: {result[:, 5].tolist()}")
    
    # 不同類別的重疊框應該都保留
    assert result.shape[0] == 2, f"應該保留 2 個檢測（不同類別），但得到 {result.shape[0]}"
    
    print(f"\n✓ 多類別 NMS 測試通過")


def test_soft_nms():
    """測試 Soft-NMS"""
    print("\n" + "=" * 60)
    print("測試 6: Soft-NMS")
    print("=" * 60)
    
    soft_nms = SoftNMS(iou_threshold=0.5, sigma=0.5, score_threshold=0.1)
    
    detections = torch.tensor([
        [100.0, 100.0, 200.0, 200.0, 0.95, 0.0],
        [110.0, 110.0, 210.0, 210.0, 0.80, 0.0],
        [300.0, 300.0, 400.0, 400.0, 0.75, 1.0],
    ], dtype=torch.float32)
    
    result = soft_nms.process(detections)
    
    print(f"✓ 輸入檢測數: {detections.shape[0]}")
    print(f"✓ 輸出檢測數: {result.shape[0]}")
    print(f"✓ 原始置信度: {detections[:, 4].tolist()}")
    print(f"✓ 調整後置信度: {result[:, 4].tolist()}")
    
    # Soft-NMS 應該降低重疊框的置信度
    assert result.shape[0] >= 2, "應該保留至少 2 個檢測"
    # 第一個檢測置信度不變
    assert result[0, 4] >= detections[0, 4] - 0.01, "第一個框置信度應保持或降低少量"
    # 第二個檢測置信度應被降低
    if result.shape[0] > 1:
        assert result[1, 4] < detections[1, 4], "重疊框的置信度應被降低"
    
    print(f"\n✓ Soft-NMS 測試通過")


def test_postprocessor_full():
    """測試完整的後處理器"""
    print("\n" + "=" * 60)
    print("測試 7: 完整後處理器")
    print("=" * 60)
    
    postprocessor = PostProcessor(
        input_size=416,
        output_size=52,
        iou_threshold=0.5,
        conf_threshold=0.5,
        max_detections=100
    )
    
    # 模擬模型預測 (cx, cy, w, h, conf, class_id)
    predictions = torch.tensor([
        [26.0, 26.0, 10.0, 10.0, 0.95, 0.0],   # 步長 8
        [26.2, 26.2, 9.8, 9.8, 0.88, 0.0],     # 重疊，低置信度
        [40.0, 40.0, 12.0, 12.0, 0.90, 1.0],   # 不同位置
    ], dtype=torch.float32)
    
    results = postprocessor(predictions, stride=8)
    
    print(f"✓ 輸入預測數: {predictions.shape[0]}")
    print(f"✓ 輸出邊界框數: {results['boxes'].shape[0]}")
    print(f"✓ 置信度: {results['scores'].tolist()}")
    print(f"✓ 類別 ID: {results['class_ids'].tolist()}")
    
    assert 'boxes' in results and 'scores' in results, "結果字典缺少鍵"
    assert results['boxes'].shape[0] > 0, "應該至少有 1 個檢測"
    
    print(f"\n✓ 完整後處理器測試通過")


def test_postprocessor_formatting():
    """測試結果格式化"""
    print("\n" + "=" * 60)
    print("測試 8: 結果格式化")
    print("=" * 60)
    
    postprocessor = PostProcessor()
    
    predictions = torch.tensor([
        [208.0, 208.0, 100.0, 100.0, 0.95, 0.0],
        [100.0, 100.0, 50.0, 50.0, 0.85, 1.0],
    ], dtype=torch.float32)
    
    results = postprocessor(predictions, stride=1)
    
    class_names = ['person', 'car', 'dog']
    formatted = postprocessor.format_results(results, class_names)
    
    print(f"✓ 格式化檢測數: {len(formatted)}")
    print(f"\n✓ 第一個檢測:")
    for key, value in formatted[0].items():
        print(f"  {key}: {value}")
    
    assert len(formatted) > 0, "應該至少有 1 個格式化檢測"
    assert 'class_name' in formatted[0], "應該包含類別名稱"
    
    print(f"\n✓ 結果格式化測試通過")


def test_convenience_functions():
    """測試便利函數"""
    print("\n" + "=" * 60)
    print("測試 9: 便利函數")
    print("=" * 60)
    
    predictions = torch.tensor([
        [208.0, 208.0, 100.0, 100.0, 0.95, 0.0],
    ], dtype=torch.float32)
    
    # 快速解碼
    decoded = decode_predictions(predictions)
    print(f"✓ 快速解碼: {decoded[0, :4].tolist()}")
    
    # 快速 NMS
    result = apply_nms(decoded, iou_threshold=0.5)
    print(f"✓ 快速 NMS: 輸出 {result.shape[0]} 個檢測")
    
    assert decoded.shape[0] > 0, "解碼應該有結果"
    assert result.shape[0] > 0, "NMS 應該有結果"
    
    print(f"\n✓ 便利函數測試通過")


def test_edge_cases():
    """測試邊界情況"""
    print("\n" + "=" * 60)
    print("測試 10: 邊界情況")
    print("=" * 60)
    
    postprocessor = PostProcessor()
    
    # 測試 1：空預測
    empty_predictions = torch.tensor([], dtype=torch.float32).reshape(0, 6)
    results = postprocessor(empty_predictions)
    
    print(f"✓ 空預測測試: 輸出 {results['boxes'].shape[0]} 個檢測")
    assert results['boxes'].shape[0] == 0, "空預測應返回空結果"
    
    # 測試 2：單一預測
    single_prediction = torch.tensor([
        [100.0, 100.0, 50.0, 50.0, 0.95, 0.0]
    ], dtype=torch.float32)
    results = postprocessor(single_prediction)
    
    print(f"✓ 單一預測測試: 輸出 {results['boxes'].shape[0]} 個檢測")
    assert results['boxes'].shape[0] == 1, "單一預測應保留"
    
    # 測試 3：低置信度預測
    low_conf = torch.tensor([
        [100.0, 100.0, 50.0, 50.0, 0.3, 0.0],  # 低於預設閾值 0.5
    ], dtype=torch.float32)
    results = postprocessor(low_conf)
    
    print(f"✓ 低置信度測試: 輸出 {results['boxes'].shape[0]} 個檢測")
    # 應該被過濾掉
    
    print(f"\n✓ 邊界情況測試通過")


def run_all_tests():
    """運行所有測試"""
    print("\n")
    print("*" * 60)
    print("開始後處理模組測試")
    print("*" * 60)
    
    try:
        test_decoder_basic()
        test_decoder_with_stride()
        test_decoder_clipping()
        test_nms_basic()
        test_nms_multi_class()
        test_soft_nms()
        test_postprocessor_full()
        test_postprocessor_formatting()
        test_convenience_functions()
        test_edge_cases()
        
        print("\n" + "*" * 60)
        print("✓ 所有測試通過！")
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
