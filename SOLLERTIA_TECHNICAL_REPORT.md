# Project Sollertia 技術總報告：在單張 Colab T4 與 4GB 筆電顯卡上從零打造的 124M / 1.22B 端到端英語大語言模型

**版本**：Final Consolidated Edition (`v0` → `Apex-v5 DUS-20L`)  
**日期**：2026 年 12 月 11 日  
**目標部署硬體**：Intel Core i7-9850H (6C/12T) + 32 GB DDR4 RAM + NVIDIA Quadro T1000 (4 GB VRAM, Turing CC 7.5)  
**雲端訓練硬體**：單張 Google Colab Pro NVIDIA Tesla T4 (15 GB VRAM, Turing CC 7.5, FP16 Tensor Cores)  
**程式碼倉庫**：`D:\Antigravity\ColabWork\sollertia\`

---

## 1. 摘要與研究定位（Executive Summary）

**Project Sollertia** 是一項完全從零開始（from scratch）的個人大語言模型系統工程與架構研究專案。從最初的 50M-token 消融對照實驗出發，專案歷經 **15 次預訓練階段（8 組 Phase 0 消融 + 7 階段規模擴張與退火）、6 代架構演進、多次自我審計與底層 Bug 修復**，最終在單張 Turing 架構（無原生 BF16）的 Colab T4 GPU 上，跑通了完整的現代 LLM 研發閉環：

$$\text{預訓練 (1.22B 不重複 tokens)} \longrightarrow \text{2K RoPE ABF 長上下文擴展} \longrightarrow \text{LLaMA-Pro 函數保真深度擴張 (12L} \to \text{20L)} \longrightarrow \text{防遺忘多輪 SFT} \longrightarrow \text{ORPO 偏好對齊} \longrightarrow \text{三錨點 Model Soup} \longrightarrow \text{本機無損自投機推論與 Web UI}$$

### 核心成果數據（嚴格同分佈 `val.bin` 與 1,000 題 95% CI 驗證）
- **驗證集困惑度（FineWeb-Edu 3M `val.bin`, `4.6018 bytes/tok`）**：從 `v0` 基線的 **`130.40`（`val_loss=4.8706`）** 壓低至旗艦版 **Sollertia-Apex-v5 (`20L, 124.39M 推論參, 2K 上下文`)** 的 **`28.25`（`val_loss=3.3410`, `val_bpb=1.0474`；純神經網路 `Hints OFF = 28.28`）**。
- **打破 61M 核心容量天花板**：透過零遺忘 **LLaMA-Pro Identity Depth Up-Scaling (`12L → 20L`, Step-0 Logit 誤差 `0.00e+00`)**，推論核心參數從 `55.81M` 擴張至 **`92.19M`（+65.2%）**；在完全相同的 `163,840`-token 2K 驗證切片上，損失由 Step-0 恆等起點 `3.3959` 降至 **`3.3410`（淨降 `-0.0549 nats` / `-1.59 PPL`）**，1,000 題 **LAMBADA PPL 由 `349.46` 暴降至 `257.54`（`-91.92 PPL`）**，**ARC-Easy (`n=1000`) 由 `42.6%` 升至 `43.8% ± 3.08%`（Base）與 `44.1% ± 3.08%`（Soup）**。
- **推論體積與真實速度反轉**：`Apex-v5 20L` FP16 權重僅 **`237.32 MiB`**（僅佔 4GB Quadro T1000 顯存 **5.9%**），在 T4 FP16 (`batch=1`) 上，**Layer-10 無損自投機解碼（`EXACT_MATCH: True`）** 單步草稿接受率達 **`79.5%`**（每輪驗證推進 **`4.13` tokens**，含 1 個必得驗證/修正 token），實現 **`1.20x` 真實牆鐘加速（`32.04 → 38.45 tok/s`）**，成功翻轉了 12L 時期因詞表頭頻寬瓶頸造成的 `0.82x` 負加速。
- **誠實定位**：本專案是高完成度的**個人研究與系統工程里程碑**；在 124M / 1.22B 規模下，模型已具備自然英文流暢度、結構化條列與基礎對話記憶，但在多步算術、嚴謹程式碼邏輯與冷門百科事實上仍存在小模型固有的幻覺上限，與 3B+ 商用模型分屬不同量級。

---

## 2. 硬體約束與問題定義（Hardware Constraints & Design Space）

本專案的設計空間受到「訓練端」與「部署端」兩組真實硬體物理瓶頸的雙重約束：

| 維度 | 訓練端（Colab Pro Tesla T4） | 推論端（筆電 Quadro T1000 + i7-9850H） | 關鍵工程意涵 |
|---|---|---|---|
| **GPU 架構與精度** | Turing CC 7.5（**無原生 BF16**） | Turing CC 7.5（**無原生 BF16**） | 必須使用原生 FP16 Tensor Cores + `GradScaler`；Norm/Softmax/RoPE 必須強制維持 FP32 以防數值溢位 |
| **顯存容量** | 15.36 GB GDDR6 | 4.00 GB GDDR5 | 推論端 237 MB FP16 權重僅佔 6% VRAM，**真正瓶頸不在顯存容量，而在訓練時間（Colab 12h 回收）與推論 `tok/s`** |
| **系統記憶體** | 12.7 GB RAM | **32.0 GB DDR4 RAM** | 早期假設利用 32GB RAM 掛載稀疏記憶表（Engram / PKM / PEER / PR #380）；實測證實其在 50M 與 1B+ 規模的真實邊界（詳見第 3.1 與第 4.3 節） |
| **詞表開銷** | GPT-2 BPE (`50,257` → 補齊 `50,304`) | 同左 | 綁定詞表 `wte/lm_head` 在 `d=640` 下佔 **`32.19M` 參數**，對 batch=1 解碼頻寬影響極大 |

---

## 3. 架構演進全史與 50M-Token 嚴格消融（Phase 0: `v0` → `v6`）

在將算力投入十億級預訓練之前，專案先在完全相同的 **50M tokens FineWeb-Edu 語料**與 **3M `val.bin`** 上進行了 8 組系統性架構消融，畫出完整的技術路線演進樹：

```mermaid
flowchart TD
    V0["v0 Baseline<br/>12L Dense d=512, AdamW<br/>PPL 130.40 (37m)"] --> V1["v1 Recursive<br/>2+4x4+2 Loops, AdamW<br/>PPL 113.93 (62m)"]
    V0 --> V0M["v0 + Muon + MTP<br/>12L Dense d=512<br/>PPL 85.99 (47m) ★等算力勝出"]
    V1 --> V15["v1.5 Recursive + Muon + MTP<br/>Continuous StepMod<br/>PPL 85.14 (74m)"]
    V15 --> V2["v2 Dual-Brain<br/>+50.3M Engram/PKM<br/>PPL 84.72 (82m)"]
    V15 --> V4["v4 Apex Core<br/>Factorized Emb + PEER<br/>PPL 86.36 (63m)"]
    V15 --> V5["v5 PR #380 N-gram Hint<br/>+ResFormer V0 + PEER<br/>PPL 81.95 ON / 84.77 OFF (84m)"]
    V5 --> V6["v6 Distill + Rho-1<br/>gpt2-medium Top-K<br/>PPL 83.70 (110m, 含CE雙梯度Bug)"]
    V5 --> A1["Apex 150M (v1 遞迴)<br/>71M 總參, 150M tok<br/>PPL 44.66 ON / 45.88 OFF"]
    V0M --> A2["Apex-v2 (12L Dense d=640)<br/>88.00M 推論參, 210M tok<br/>PPL 37.47"]
    A2 --> A3["Apex-v3 (12L Dense d=640)<br/>620M tok + 退火 + SFT/ORPO/Soup<br/>PPL 31.70 (2A) / 33.84 (2B)"]
    A3 --> A4["Apex-v4 (12L + L6 監督 + 2K ABF)<br/>1.02B tok, 2K 上下文<br/>1K PPL 29.48 / 2K PPL 30.73"]
    A4 --> A5["Apex-v5 (LLaMA-Pro DUS 20L)<br/>124.39M 推論參, 1.22B tok, 2K<br/>2K PPL 28.25 ★全系列冠軍"]
```

### 3.1 Phase 0（50M Tokens 同預算）消融實驗總表

| 實驗代號 | 架構類型 | 總參 / 核心參 / RAM 稀疏參 | T4 訓練耗時 | 吞吐 (估) | `val_loss` (ON / OFF) | `val_bpb` | `PPL` | 關鍵歸因結論 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `v0_baseline` | 12L Dense (`d=512`), AdamW | 60.0M / 34.2M / 0 | 37.5m | ~22.2k | 4.8706 / 4.8706 | 1.5270 | 130.40 | 標準 Llama 基線 |
| `v1_recursive` | 遞迴 4 圈 (`2+4×4+2`), AdamW | 49.4M / 23.7M / 0 | 62.5m | ~13.3k | 4.7356 / 4.7356 | 1.4847 | 113.93 | 同 token 贏 `-0.135`，但耗時慢 **1.67×** |
| **`v0_muon_mtp`** | **12L Dense (`d=512`), Muon+MTP** | **63.4M / 37.6M / 0** | **47.1m** | **~17.7k** | **4.4542 / 4.4542** | **1.3964** | **85.99** | **等算力王者！Muon+MTP 貢獻 `-0.416 nats`** |
| `v1_5_muon_mtp` | 遞迴 4 圈, Muon+MTP+StepMod | 53.0M / 27.3M / 0 | 74.3m | ~11.2k | 4.4443 / 4.4443 | 1.3933 | 85.14 | 僅比 `v0+Muon+MTP` 贏 `0.010`，卻慢 **1.58×** |
| `v2_dual_brain` | `v1.5` + 50.3M Engram/PKM | 104.5M / 28.4M / 50.3M | 81.7m | ~10.2k | 4.4394 / 4.4394 | 1.3918 | 84.72 | 50.3M 稀疏表淨收益僅 **`-0.0049 nats`**（雜訊內） |
| `v4_apex_core` | `v1.5` + 低秩詞表(128) + PEER | 101.8M / 45.0M / 50.3M | 63.2m | ~13.2k | 4.4585 / 4.4585 | 1.3978 | 86.36 | 低秩詞表釋放 19M 參數，但短跑輸出瓶頸小幅掉分 |
| `v5_ngram_hint` | `v1.5` + ResFormer + PEER + PR#380 | 71.2M / 28.7M / 16.8M | 84.1m | ~9.9k | **4.4061** / 4.4400 | 1.3813 | **81.95** | PR #380 早期白賺 **`-0.0339 nats`**；Hints OFF 與 `v1.5` 打平 |
| `v6_distill_rho1` | `v5` + `gpt2-medium` 蒸餾 + Rho-1 | 71.2M / 28.7M / 16.8M | 109.7m | ~7.6k | 4.4272 / 4.4442 | 1.3880 | 83.70 | 後續審計抓出 `detach()` CE 雙倍梯度 Bug（詳第 8 節） |

> [!TIP]
> **Phase 0 最具決定性的工程轉折點**：補跑對照組 **`v0_muon_mtp`** 後，我們徹底拆解了「遞迴架構」與「Muon 優化器 + MTP」的貢獻——超過 **90%** 的損失降幅來自 **Muon（正交化動量）+ Multi-Token Prediction**，而 4 圈遞迴（等效 20 層）雖然同 token 數微贏 `0.010 nats`，但訓練與推論速度都慢了 **1.58×–1.67×**。因此從 **Apex-v2** 開始，專案果斷回歸 **極簡高效 Dense Transformer (`d=640, GQA 10:5, SwiGLU 1728, QK-Norm, ResFormer V0, Muon + MTP`)**，將所有節省下來的 GPU 時間全部轉化為規模與資料紅利！

---

## 4. 核心架構創新與系統物理分析（Core Innovations）

### 4.1 創新 #1：LLaMA-Pro 函數保真深度擴張（Identity Depth Up-Scaling, `12L → 20L`）

當 `Apex-v4` 在 12 層（核心 `55.81M` 推論參）從 `Apex-v3`（`620M` tokens, 1K `3.4565`）推進到 `940M` tokens（1K `3.3837`）時，累計語料增加 **51.6%** 僅再換回 **`-0.0728 nats`**，下游指標進入平台期，確認已觸及參數容量天花板。如果在 T4 上從隨機初始化重訓一顆 124M–200M 模型，6 小時僅能看 ~150M tokens，遠低於 Chinchilla 比例。

為此，我們在 **[upscale_dus.py](file:///D:/Antigravity/ColabWork/sollertia/upscale_dus.py)** 實作了 **LLaMA-Pro 函數保真深度擴張**：
- 保留前兩層 `blocks[0..1]` 位置不動（確保 `block 1` 的 PR #380 提示融合位點完全相容）。
- 在 `blocks[2..11]` 之間均勻插入 **8 個新殘差塊**（最終位於索引 `[3, 5, 7, 9, 12, 14, 16, 18]`），每個新塊複製父層的所有權重（`wq, wk, wv, w1, w3, norms`），僅將殘差出口投影歸零：
  $$W_{o}^{(\text{new})} = \mathbf{0}, \qquad W_{2}^{(\text{new})} = \mathbf{0} \implies \text{Block}_{\text{new}}(x) = x + \mathbf{0} + \mathbf{0} \equiv x$$
- **數學等價性與驗證切片差異說明**：擴張後的 20 層模型（`124.39M` 推論參 / `92.19M` 核心）在 Step 0 與 12 層 `Apex-v4` 的最大 Logit 誤差實測為 **`0.00e+00`**。需特別說明的是：訓練腳本在 `Apex-v5 20L` 記錄到的 Step-0 `init val_loss = 3.3959`（PPL 29.84）與 `Apex-v4` Wave 1B 終點 `3.4252`（PPL 30.73）相差 `0.0293 nats`，原因並非權重不等價，而是兩次運行因防 OOM 使用了不同的微批次大小——`train.py` 固定評估 `eval_batches = 40` 批，Wave 1B（`micro_batch_size=4`）掃描 `val.bin` 前 `327,680` tokens，而 `Apex-v5 20L`（`micro_batch_size=2`）掃描 `val.bin` 前 `163,840` tokens（加上提示表換為 200M 四域索引）。
- **打破容量牆的嚴格同切片實證**：在同一 `163,840`-token 2K 驗證切片上，20L 模型從 Step-0 恆等起點 `3.3959` 經過 200M 新鮮四域 2K 續訓，最終壓低至 **`3.3410`（PPL 28.25，對自家 12L 等價起點淨降 `-0.0549 nats` / `-1.59 PPL`）**，且在完全相同的 1,000 題測集上將 LAMBADA PPL 由 `349.46` 暴降至 **`257.54`（`-91.92 PPL`）**。

### 4.2 創新 #2：零參數中間層深度監督與無損自投機解碼（及 `12L → 20L` 速度反轉物理）

我們在 `SollertiaV0` 中加入零額外參數的中間層輔助損失（12L 在 Layer 6；20L 在 Layer 10）：
$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{CE}}\big(W_{\text{lm}}\,\text{RMSNorm}(h_L),\, y\big) + 0.05 \cdot \mathcal{L}_{\text{CE}}\big(W_{\text{lm}}\,\text{RMSNorm}(h_{L/2}),\, y\big) + 0.2 \cdot \mathcal{L}_{\text{MTP}}$$

- **訓練期正則紅利**：在相同設定消融中，加入 `0.05` 中間層監督使完整 12 層模型的純神經 `Hints OFF val_loss` 免費改善 **`-0.0104 至 -0.0186 nats`**，零額外推論參數。
- **推論期無損自投機解碼（[speculative_decode.py](file:///D:/Antigravity/ColabWork/sollertia/speculative_decode.py)）**：用前 $L/2$ 層快速連續草擬 $\gamma = 4$ 個 token，再用完整 $L$ 層一次並行驗證，數學上保證與標準解碼 **100% 逐字等價（`EXACT_MATCH: True`）**。因每次完整驗證必定產出「接受的草稿數 $+ 1$ 個驗證／修正 token」，故每輪驗證推進量滿足 $\mathbb{E}[\text{tok/verify}] \approx 1 + \gamma \cdot \text{accept\_rate}$（$\gamma=4$ 時：`1 + 4×0.411 = 2.64 ≈ 2.67`、`1 + 4×0.795 = 4.18 ≈ 4.13`，尾差來自 128-token 截斷邊界）。
- **系統屋頂線（Roofline）誠實實測——為何 12L 變慢、20L 卻變快？**

| 模型規格 | 核心 / 詞表權重比 | 標準 KV Cache (`tok/s`) | 中間層自投機 (`tok/s`) | 草稿接受率 / 每輪驗證推進 | **真實牆鐘加速比** |
|---|---:|---:|---:|---:|---:|
| **Apex-v4 (12L)** | `55.81M / 32.19M` (**1.73×**) | **45.99 tok/s** | 37.93 tok/s (`L6`) | `41.1%` / `2.67 tok` | **`0.82x`（變慢 18%）** |
| **Apex-v5 (20L)** | `92.19M / 32.19M` (**2.86×**) | 32.04 tok/s | **38.45 tok/s (`L10`)** | **`79.5%` / `4.13 tok`** | **`1.20x`（真加速 +20%）** |

**物理歸因**：在 `batch=1` 記憶體頻寬受限的生成過程中，每次草稿步仍需讀取整張 `32.19M` 的 `lm_head` 權重。12L 模型的前 6 層僅 `27.5M`，加上 `lm_head` 單步仍需讀近 `60M` 權重（佔整模 68%），且 6 層草稿接受率僅 `41.1%`，導致頻寬與 kernel 排程反虧 18%；而當模型深化至 **20L**，不僅核心/詞表比擴大到 **2.86×**，10 層草稿頭的語義能力更使接受率躍升至 **`79.5%`**（每次驗證平均推進 `4.13` tokens），成功翻轉為 **`1.20x` 真實無損加速**！

### 4.3 創新 #3：PR #380 無參數提示庫衰減曲線與 Infini-gram 變長長後綴原型

我們嚴格執行了 **A/B 互斥防洩漏建表 + 35% Hint Dropout + 開關雙軌評測**，完整紀錄了短 2/3/4-gram 統計表隨預訓練規模的邊際收益衰減曲線：

| 預訓練規模 | 世代 | Hints ON `val_loss` | Hints OFF `val_loss` | **PR #380 淨收益** | 機制解讀 |
|---|---|---:|---:|---:|---|
| 50M tokens | `v5` | 4.4061 | 4.4400 | **`-0.0339 nats`** | 網路尚未背熟高頻短片語，查表大幅補足 |
| 150M tokens | `Apex (v1)` | 3.7990 | 3.8261 | **`-0.0271 nats`** | 仍具顯著輔助價值（約降 2.7% PPL） |
| 940M tokens | `Apex-v4 (1K)` | 3.3837 | 3.3905 | **`-0.0068 nats`** | 高頻 2/3/4-gram 已被神經權重完全內化 |
| 1.22B tokens | `Apex-v5 (2K)` | 3.3410 | 3.3420 | **`-0.0010 nats`** | 2/3/4-gram 徹底飽和，門控自動收斂趨零 |

為驗證是否能透過 **變長長後綴檢索（Infini-gram 路線）** 挽救 32GB CPU RAM 的異構價值，我們實作了 **[infinigram_cpu.py](file:///D:/Antigravity/ColabWork/sollertia/infinigram_cpu.py)**（支援 `5/6/8/10/12/16-gram`、`lexsort` 精確計數歸併、32-bit 碰撞守衛、單 token CPU 查詢僅 **`0.052 ms`**）。在 25M-token 外部索引對嚴格隔離 `val.bin` 的實測中，長後綴（`≥5-gram`）命中率為 **`1.963%`**，整體損失變動 **`-0.0001 nats`**（命中處 `-0.0011 nats`）。這項誠實負面/邊界結果證明：**在通用網頁分佈上，Infini-gram 至少需要數十億 token 的後綴陣列（Suffix Array）才能拉高長片段命中率；在筆電端最務實的用法是拿它索引使用者自己的特定專業文檔或程式碼庫**。

### 4.4 創新 #4：2K RoPE ABF + 10% 回放 SFT + 零參考模型 ORPO + 三錨點 Model Soup

```mermaid
flowchart LR
    B["2K Base Champion<br/>Apex-v5 20L (1.22B)<br/>PPL 28.25 | LAMBADA 257.5"] --> S["2K Multi-Turn SFT<br/>20k 對話 + 10% 預訓練回放<br/>val_loss 1.8735"]
    S --> O["Zero-Ref ORPO<br/>4k Capybara 偏好對<br/>val_loss 2.5394 | pref_acc 63.5%"]
    B --> M["3-Anchor Model Soup<br/>0.25 Base + 0.20 SFT + 0.55 ORPO<br/>ARC-E 44.1% | HS 34.2% | D-4 100%"]
    S --> M
    O --> M
```

- **2K RoPE ABF**：將 `max_seq_len` 由 `1024 → 2048` 並調整基頻 `rope_theta: 10,000 → 50,000`，在 T4 上零 OOM、零梯度爆炸完成雙倍上下文擴展。
- **防遺忘後訓練**：早期 `Apex-v2` 裸跑 SFT 曾造成 LAMBADA PPL 從 `927` 崩盤至 `8,501`；加入 **10% 乾淨預訓練語料回放** ＋ **三錨點權重融合（`0.25 Base + 0.20 SFT + 0.55 ORPO`）** 後，`Apex-v5 20L Soup` 成功將 LAMBADA PPL 守在 **`399.96`**（比 `Apex-v3 Soup` 的 `1,133` 改善近 3 倍！），同時把 **ARC-Easy 拉上 `44.1%`**、**HellaSwag 拉上 `34.2%`**，並保持 **`100.0% Distinct-4`** 零重複。

---

## 5. 全世代統一實驗帳本（Unified Cross-Generation Ledger）

> [!NOTE]
> 本表嚴格區分「訓練總參（含 MTP 訓練頭）」與「推論總參（已移除 MTP 與重複綁定 `lm_head`）」，所有 `val_loss / val_bpb / PPL` 均在完全相同的 3M FineWeb-Edu `val.bin` 量測。

| 世代與階段 | 層數與寬度 | 推論總參 / 核心參 | FP16 體積 | 累計不重複語料 | 上下文 | 單階段 T4 耗時 | `val_loss` (ON / OFF) | `val_bpb` | `PPL` (ON / OFF) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `v0_baseline` | 12L, `d=512` | 59.98M / 34.22M | ~114 MiB | 50M | 1K | 0.62 h | 4.8706 / 4.8706 | 1.5270 | 130.40 / 130.40 |
| `v0_muon_mtp` | 12L, `d=512` | 59.98M / 34.22M | ~114 MiB | 50M | 1K | 0.79 h | 4.4542 / 4.4542 | 1.3964 | 85.99 / 85.99 |
| `v1_5_muon_mtp` | 遞迴 4×4, `d=512` | 49.43M / 23.68M | ~95 MiB | 50M | 1K | 1.24 h | 4.4443 / 4.4443 | 1.3933 | 85.14 / 85.14 |
| `v5_ngram_hint` | 遞迴 4×4 + PEER | 67.85M / 25.32M (+16.8M) | 129.5 MiB | 50M | 1K | 1.40 h | 4.4061 / 4.4400 | 1.3813 | 81.95 / 84.77 |
| `Apex (v1 150M)` | 遞迴 4×4 + PEER | 67.85M / 25.32M (+16.8M) | 129.5 MiB | 150M | 1K | 3.90 h | 3.7990 / 3.8261 | 1.1910 | 44.66 / 45.88 |
| `Apex-v2 (210M)` | 12L Dense, `d=640` | 88.00M / 55.81M | 167.90 MiB | 210M | 1K | 4.35 h | 3.6236 / — | 1.1360 | 37.47 / — |
| `Apex-v3 (2A)` | 12L Dense, `d=640` | 88.00M / 55.81M | 167.90 MiB | 470M | 1K | 4.64 h | 3.4565 / — | 1.0836 | 31.70 / — |
| `Apex-v3 (2B 退火)` | 12L Dense, `d=640` | 88.00M / 55.81M | 167.90 MiB | 620M | 1K | 2.66 h | 3.5216 / — | 1.1041 | 33.84 / — |
| `Apex-v4 (Wave 1A)` | 12L + L6 監督 | 88.00M / 55.81M | 167.90 MiB | 940M | 1K | 6.61 h | 3.3837 / 3.3905 | 1.0608 | 29.48 / 29.68 |
| `Apex-v4 (Wave 1B)` | 12L + 2K ABF | 88.00M / 55.81M | 167.90 MiB | **1.02B** | **2K** | 1.80 h | 3.4252 / 3.4276 | 1.0738 | 30.73 / 30.80 |
| **`Apex-v5 (DUS-20L)`** | **20L + L10 監督** | **124.39M / 92.19M** | **237.32 MiB** | **1.22B** | **2K** | **6.19 h** | **3.3410 / 3.3420**\* | **1.0474** | **28.25 / 28.28**\* |

*\*註：`Apex-v5 (DUS-20L)` 的 2K 驗證因 `micro_batch_size=2` 評估 `val.bin` 前 `163,840` tokens（其 Step-0 12L 等價起點為 `3.3959 / PPL 29.84`），而 `Apex-v4 (Wave 1B)` 因 `micro_batch_size=4` 評估前 `327,680` tokens。*

---

## 6. 下游基準評測與 1,000 題 95% 信賴區間檢定

早期評測（`Apex-v2` / `Apex-v3`）採用 200 題子集，其 95% 抽樣誤差高達 `±6.6%`。為確保封版結論的統計嚴謹性，我們在 **[eval_bench.py](file:///D:/Antigravity/ColabWork/sollertia/eval_bench.py)** 加入了 **Wald 常態近似 95% 信賴區間**（$\pm 1.96\sqrt{p(1-p)/n}$），並對 **`Apex-v4 12L`** 與 **`Apex-v5 20L`** 執行 **1,000 題硬碰硬對決**（誤差收斂至 `±2.4%–3.1%`）：

| 模型（含訓練語料與上下文） | 題數 $n$ | HellaSwag | LAMBADA Acc | LAMBADA PPL | ARC-Easy | Winogrande | Distinct-4 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Apex-v2` Base (210M, 1K) | 200 | `30.0% ± 6.4%` | `14.0% ± 4.8%` | `927.59` | — | — | `99.47%` |
| `Apex-v3` Base (620M, 1K) | 200 | `32.5% ± 6.5%` | `21.0% ± 5.6%` | `282.73` | `39.0% ± 6.8%` | — | `100.0%` |
| `Apex-v3` Soup (620M, 1K) | 200 | `36.0% ± 6.7%` | `12.5% ± 4.6%` | `1133.26` | `37.5% ± 6.7%` | — | `100.0%` |
| **`Apex-v4 12L` Base (1.02B, 2K)** | **1,000** | `33.9% ± 2.93%` | `19.8% ± 2.47%` | `349.46` | `42.6% ± 3.06%` | `51.9% ± 3.10%` | `99.45%` |
| **`Apex-v5 20L` Base (1.22B, 2K)** | **1,000** | `33.8% ± 2.93%` | **`21.5% ± 2.55%`** | **`257.54`** | `43.8% ± 3.08%` | **`52.9% ± 3.09%`** | **`100.0%`** |
| **`Apex-v5 20L` Soup (1.22B, 2K)** | **1,000** | **`34.2% ± 2.94%`** | `18.9% ± 2.43%` | `399.96` | **`44.1% ± 3.08%`** | `51.3% ± 3.10%` | **`100.0%`** |

### 統計判讀
1. **明確跨越誤差線的顯著進步**：在嚴格同測集對照下，`Apex-v5 20L` 相比 `Apex-v4 12L` 的 2K 驗證損失淨降 `-0.0549 nats`（同 164k 切片：`3.3959 → 3.3410`）、**1,000 題 LAMBADA PPL 暴降 `-91.92`（`349.46 → 257.54`）**，且後訓練收斂損失全面領先（SFT `1.9074 → 1.8735`、ORPO `2.6140 → 2.5394`）。（註：`v3 Base` 的 `282.73` 與 `v4 Base` 的 `285.08` 是在 `n=200` 子集上幾乎打平；擴大到 `n=1000` 時 `v4` 為 `349.46`，而 `v5` 大幅推進至 `257.54`。）
2. **誤差帶內的一致正向趨勢**：在 1,000 題下，`Apex-v5 20L Base` 於 ARC-Easy（`42.6% → 43.8%`；`Soup` 達 `44.1%`）、LAMBADA Acc（`19.8% → 21.5%`）、Winogrande（`51.9% → 52.9%`）全線走高，HellaSwag 則在 `33.8%–34.2%` 打平。

---

## 7. 固定 10 題盲測與失敗模式分析（Qualitative Blind Eval）

對最終旗艦 **[soup_chat_apex_v5_20l_fp16.pt](file:///D:/Antigravity/ColabWork/sollertia/runs/sollertia_apex_v5_20l/soup_chat_apex_v5_20l_fp16.pt)** 執行 10 題固定英文盲測（完整 JSON 存於 [qual_10q_v5_soup.json](file:///D:/Antigravity/ColabWork/sollertia/runs/sollertia_apex_v5_20l/qual_10q_v5_soup.json)）：

| 測試類別 | 實際表現（節錄） | 誠實評語 |
|---|---|---|
| **基礎常識定義** | *"Photosynthetic organisms convert light and carbon dioxide into glucose and water."* / *"The capital of France (Paris) is Paris."* | 巴黎首都正確、光合作用答對反應物與葡萄糖，但**副產物誤答成 `water`（正確應為 `oxygen`）**，且延伸句偶爾出現幻覺（誤將溫室描述為植物） |
| **結構化條列跟隨** | `1. Enhanced Physical Health: ... 2. Improve Communication Skills: ... 3. Promote Social Media Use: ...` | 嚴格遵守三點編號與小標格式，但第 2、3 點語意發散至社交媒體 |
| **多輪人名記憶** | `User: Hi! My name is Alex.` → `User: What is my name?` → *"Thanks, Alex! ..."* | 準確記住跨輪人名，但對後句追問的回答仍偏向禮貌客服套話 |
| **程式碼格式與邏輯** | 輸出合法 Markdown ` ```python\ndef check_even(number, int):\n return None / False\n``` ` | 已學會函式簽名與程式碼區塊格式，但尚未具備正確 Python 邏輯能力 |
| **多步算術應用題** | `60 mph × 2.5 hours` → 寫出公式結構但算錯數值（`4.25 + 0.20`） | 典型 ~100M 參數級距的算術推理天花板 |

---

## 8. 誠實工程覆盤：抓出並修正的 7 個真實 Bug 與無效假設

本專案最珍貴的資產不只是最終權重，更是透過持續自我審計與外部審計抓出並根治的 **7 項關鍵問題**：

1. **v1 Sandwich Norm 初始化雜訊放大**：初期遞迴模型因每圈前後雙 Norm 放大殘差方差導致收斂困難；改用 **Pre-Norm + LayerScale (0.5)** 後立刻救回 `-0.82 nats` 並省下 `3.9 GB` 訓練顯存。
2. **`_init_weights()` 靜默覆寫自訂偏置 Bug**：早期 `SollertiaV1._init_weights()` 在所有子模組初始化後執行全域線性層歸零，意外抹除了 GLA 衰減門、Engram 門控與 Hint 門控的負偏置初值；已於 `model.py` 修正為先做通用初始化、再還原客製化門控偏置。
3. **`hint_corpus.py` 分塊計數覆蓋 Bug**：外部審計用 `[1, 2, 3] × 100` 複現出同一分塊內重複命中同槽位時只記為 `1` 的競態覆寫；已於 `hint_corpus.py` 與 `infinigram_cpu.py` 全面改用 `np.lexsort` 排序後精確歸併計數。
4. **`v6` 蒸餾損失 `detach()` 雙倍 CE 梯度 Bug**：`out["loss"] - out["ce_loss"]` 因 `ce_loss` 已經 `.detach()`，導致數值相消但反向傳播仍回傳一份完整 CE 梯度；後續明確將 `v6` 標記為無效歸因對照，並避免該寫法流入後續版本。
5. **2K 長序列 SFT / ORPO 在 T4 15GB 上 OOM**：當上下文拉至 2048 且 `batch_size=8` 時，滿長 FP32 Logits 可達 `3.07 GiB`（實測在動態填充至 ~1,688 tokens 的微批次上嘗試配置 `2.53 GiB` 即觸發 OOM）；已在 `sft_train.py` 與 `orpo_train.py` 加入自動感測長上下文/深層模型並縮放微批次（維持相同等效批次 32），從此全程零 OOM。
6. **12L 自投機解碼的 `0.82x` 誠實檢核**：不因接受率好看就宣稱加速；補測真實牆鐘 `tok/s` 後誠實揭露 12L 反慢 18%，並藉由深入屋頂線分析，最終在 20L `Apex-v5` 成功實現 **`1.20x` 真加速**。
7. **200 題抽樣雜訊與跨代混比清零**：淘汰 200 題（`±6.6%` CI）的過度解讀，統一升級為 **1,000 題含 95% CI 報表**與本報告第 5 節的全世代統一帳本。

---

## 9. 本機部署架構與完整驗證紀錄

所有最終權重皆已於 Windows 本機完成嚴格載入檢核（`weights_only=True`, `strict=True`, 零 NaN/Inf, KV Cache 與完整前向最大誤差 `≤ 1.43e-05`）：

| 本地權重路徑（`D:\Antigravity\ColabWork\sollertia\runs\`） | 層數 / 上下文 | 檔案大小 | 張量數 | `NaN/Inf` | KV Cache 最大誤差 | 用途 |
|---|---|---:|---:|---:|---:|---|
| `sollertia_apex_v5_20l\soup_chat_apex_v5_20l_fp16.pt` | **20L / 2048** | **237.3 MB** | 246 | **0** | **`8.11e-06`** | **預設旗艦對話模型** |
| `sollertia_apex_v5_20l\base_v5_20l_fp16.pt` | 20L / 2048 | 237.3 MB | 246 | 0 | `1.10e-05` | 2K 續寫與評測底座（PPL 28.25） |
| `sollertia_apex_v5_20l\sft_apex_v5_20l_fp16.pt` | 20L / 2048 | 237.3 MB | 246 | 0 | `1.36e-05` | 2K SFT 對話模型 |
| `sollertia_apex_v5_20l\orpo_apex_v5_20l_fp16.pt` | 20L / 2048 | 237.3 MB | 246 | 0 | `1.43e-05` | 2K ORPO 偏好對齊模型 |
| `sollertia_apex_v4_1b\soup_chat_apex_v4_fp16.pt` | 12L / 2048 | 167.9 MB | 150 | 0 | 通過 | 1.02B 12L 里程碑對話模型 |
| `sollertia_apex_v4_1b\base_1b_2k_fp16.pt` | 12L / 2048 | 167.9 MB | 150 | 0 | 通過 | 1.02B 12L 2K 底座 |

### 本機一鍵啟動方式
```powershell
# 方式 A：啟動零依賴本地暗黑模式 ChatGPT 風格網頁介面（SSE 逐字串流 + 即時 tok/s / VRAM 監控）
python D:\Antigravity\ColabWork\sollertia\sollertia_web.py

# 方式 B：啟動終端機串流多輪互動對話（/clear 清除歷史）
python D:\Antigravity\ColabWork\sollertia\infer_laptop.py --interactive --chat
```

---

## 10. 未來路線圖（Next-Gen Roadmap）

若未來於工作站（例如 **Z640 + RTX A4500 20 GB**）開啟下一代 **Sollertia-v6**，基於本專案已驗證的物理定律，投入產出比最高的三條路線如下：
1. **突破 300M–500M 參數規模（搭配原生 BF16 / Ampere Tensor Cores）**：直接把 `Apex-v5 20L (124M)` 作為基底，或從頭以 `d=1024, 24L`（~350M）搭配 Muon + MTP 訓練 3B–5B tokens；在此規模上，Layer-Mid 無損自投機加速比有望從 `1.20x` 進一步放大至 `1.4x–1.6x`。
2. **詞表壓縮與領域專屬 Infini-gram**：改採 16k–32k 緊湊詞表減少 `lm_head` 頻寬開銷，並將 **[infinigram_cpu.py](file:///D:/Antigravity/ColabWork/sollertia/infinigram_cpu.py)** 升級為磁碟映射（mmap）的 **Suffix Array**，專門索引使用者本機技術文件、個人筆記或特定程式碼庫，真正發揮筆電 32GB RAM 的長尾精確檢索優勢。
3. **高密度離線 Top-K 強教師蒸餾（修正後管線）**：在 20GB VRAM 上以同詞表或投影對齊的 1.5B–3B 強開源教師離線快取 Top-32 Logits，配合乾淨修復後的 KL + Soft-Rho-1 損失，在同等語料下進一步拉高常識與多步推理分數。
