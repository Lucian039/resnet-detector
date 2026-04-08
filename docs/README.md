# 文檔索引

## 📚 完整文檔列表

本項目提供以下完整文檔：

### 📖 核心文檔

| 文檔 | 描述 | 適用人群 |
|------|------|---------|
| [快速開始](QUICKSTART.md) | 安裝、驗證、基本使用 | 所有用戶 ✓ |
| [API 文檔](API.md) | 詳細的 API 參考 | 開發者 |
| [配置指南](CONFIG.md) | 模型配置和超參數 | 研究者 |
| [架構設計](ARCHITECTURE.md) | 系統架構和設計原則 | 進階用戶 |
| [貢獻指南](CONTRIBUTING.md) | 開發和貢獻流程 | 貢獻者 |

---

## 🚀 快速導航

### 我是新手，想快速開始
→ 閱讀 [快速開始指南](QUICKSTART.md)

### 我想了解各個 API
→ 查看 [API 文檔](API.md)

### 我想自定義模型配置
→ 參考 [配置指南](CONFIG.md)

### 我想深入理解系統架構
→ 學習 [架構設計文檔](ARCHITECTURE.md)

### 我想為項目做貢獻
→ 遵循 [貢獻指南](CONTRIBUTING.md)

---

## 📋 文檔內容速覽

### 快速開始 (QUICKSTART.md)
- ✓ 安裝步驟
- ✓ 驗證安裝
- ✓ 基本使用示例
- ✓ 配置文件說明
- ✓ 常見問題

### API 文檔 (API.md)
- ✓ Backbone API
  - `build_backbone()`
  - `ResNet` 類
  - `BasicBlock` 和 `Bottleneck`
- ✓ Neck API
  - `build_neck()`
  - `SPPF` 類
- ✓ Head API
  - `build_head()`
  - `DecoupledHead` 類
- ✓ Utils API
  - `Conv` 基礎模組
- ✓ 完整示例

### 配置指南 (CONFIG.md)
- ✓ 配置文件位置和結構
- ✓ Backbone 配置選項
- ✓ Neck 配置選項
- ✓ Head 配置選項
- ✓ 訓練/數據配置
- ✓ 預設配置模版
  - 輕量級版本
  - 標準版本
  - 高精度版本
- ✓ 動態配置方法
- ✓ 性能參考表

### 架構設計 (ARCHITECTURE.md)
- ✓ 設計原則
- ✓ 整體架構
- ✓ 各組件詳細設計
- ✓ 模塊間通信
- ✓ 擴展指南
- ✓ 性能優化
- ✓ 配置管理
- ✓ 測試策略
- ✓ 未來擴展方向

### 貢獻指南 (CONTRIBUTING.md)
- ✓ 開發流程
- ✓ 代碼規範
  - Python 風格
  - 命名規範
  - 文檔字符串
- ✓ 添加新功能
- ✓ 測試要求
- ✓ 文檔更新
- ✓ 提交消息規範
- ✓ Issue 報告
- ✓ 行為守則

---

## 💡 使用場景示例

### 場景 1：我想訓練一個檢測模型

1. 閱讀 [快速開始](QUICKSTART.md) - 了解基本概念
2. 查看 [配置指南](CONFIG.md) - 選擇合適的配置
3. 參考 [API 文檔](API.md) - 實現訓練代碼

### 場景 2：我想優化推理速度

1. 查看 [配置指南](CONFIG.md) - 輕量級配置
2. 學習 [架構設計](ARCHITECTURE.md) - 性能優化部分
3. 參考 [API 文檔](API.md) - 了解各參數影響

### 場景 3：我想添加新的 Backbone

1. 閱讀 [架構設計](ARCHITECTURE.md) - 擴展指南
2. 學習 [貢獻指南](CONTRIBUTING.md) - 開發規範
3. 查看 [API 文檔](API.md) - API 設計參考

### 場景 4：我想為項目貢獻代碼

1. 閱讀 [貢獻指南](CONTRIBUTING.md) - 完整流程
2. 了解 [架構設計](ARCHITECTURE.md) - 系統設計
3. 遵循代碼規範 - 提交高質量 PR

---

## 🔍 常見查詢快速定位

| 查詢 | 位置 |
|------|------|
| 如何安裝？ | [QUICKSTART.md](QUICKSTART.md#安裝) |
| ResNet50 輸出維度？ | [API.md](API.md#backbone-api) |
| 如何修改配置？ | [CONFIG.md](CONFIG.md) |
| SPPF 如何工作？ | [ARCHITECTURE.md](ARCHITECTURE.md#neck-架構) |
| 代碼規範是什麼？ | [CONTRIBUTING.md](CONTRIBUTING.md#代碼規範) |
| 如何提交 PR？ | [CONTRIBUTING.md](CONTRIBUTING.md#開發流程) |
| 支持 GPU 嗎？ | [QUICKSTART.md](QUICKSTART.md#常見問題) |
| 預設配置有哪些？ | [CONFIG.md](CONFIG.md#常用配置預設) |

---

## 📞 獲取幫助

如果文檔中找不到答案：

1. **查看 GitHub Issues** - 可能已有相同問題
2. **查看測試代碼** - `test.py` 含有使用示例
3. **提交新 Issue** - 參考 [貢獻指南](CONTRIBUTING.md#報告-issue)

---

## 📝 文檔更新計畫

- [ ] 添加訓練教程
- [ ] 添加推理示例
- [ ] 添加性能對比
- [ ] 添加常見錯誤解決
- [ ] 添加視頻教程

---

**本項目文檔最後更新：2026-04-08**

建議閱讀順序：
```
1. README.md (項目概述)
   ↓
2. QUICKSTART.md (快速開始)
   ↓
3. API.md 或 CONFIG.md (按需選擇)
   ↓
4. ARCHITECTURE.md (深入理解)
   ↓
5. CONTRIBUTING.md (參與開發)
```
