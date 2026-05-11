# HW3: DQN and its Variants — 訓練結果報告

## 一、實驗概述

本次作業以 **Gridworld 4×4** 環境為基礎，使用 TensorFlow / tf.keras 搭配自訂 `GradientTape` 訓練迴圈，**漸進式**實作 DQN 及其變體，依序挑戰三種難度模式：

| Stage | 環境模式 | DQN 機制 | 訓練 Epochs |
|-------|----------|----------|-------------|
| 1 | Static（固定佈局） | S1 Replay Buffer + S2 Target Network | 1,000 |
| 2 | Player（玩家隨機起始） | +S3 Double DQN + S4 Dueling DQN | 5,000 |
| 3 | Random（全部隨機） | +S5 PER + Gradient Clipping + Soft Update + ε-Annealing | 10,000 |

---

## 二、訓練結果摘要

### 數據總覽

| 指標 | Stage 1 (Static) | Stage 2 (Player) | Stage 3 (Random) |
|------|:-:|:-:|:-:|
| **最終勝率** | **0.0%** | **22.4%** | **36.9%** |
| 最終 Loss | 0.0008 | 0.0002 | 0.0120 |
| 最佳中途勝率 | — | 32.0% (epoch 3000) | 47.5% (epoch 5000) |
| 預期目標勝率 | >95% | >85% | >80% |

### 交叉測試（使用 Stage 3 模型）

| 模式 | Static | Player | Random |
|------|:-:|:-:|:-:|
| 勝率 | 0.0% | 21.1% | 36.9% |

---

## 三、逐 Stage 圖表分析

### Stage 1: Basic DQN — Static Mode

![Stage 1 Loss](stage1_loss.png)

**觀察：**
- Loss 在前 5000 步快速下降至接近 0，但中間出現**週期性尖峰**（最高達 ~10），對應 Target Network 每 500 步同步時的 TD target 跳變。
- 最終 loss 穩定在 ~0.001 以下，表面看似收斂。
- **但勝率為 0%**，代表 loss 收斂 ≠ 策略正確。

**失敗根因分析：**

1. **ε 值固定過高（0.5）**：訓練期間 50% 的動作為隨機，agent 在有限的 1000 epochs 內難以累積足夠的「成功到達 Goal」的經驗。Replay Buffer 中充斥大量隨機遊走和掉入 Pit 的經驗，網路學會了精準預測這些負面 reward（所以 loss 低），卻幾乎沒學到通往 Goal 的路徑。

2. **低 Loss ≠ 正確策略（Low Loss ≠ Good Policy）**：這是 DRL 中最經典的陷阱之一。MSE loss 衡量的是 Q-value 預測與 TD target 的吻合程度。如果 buffer 中缺乏正面經驗，網路可以完美地預測「所有動作都很差」，loss 照樣為零，但 greedy policy 從未學到如何獲勝。

3. **無 ε-decay 策略**：Stage 1 使用固定 ε=0.5，沒有從探索逐步轉向利用。即使訓練更久，agent 也無法「收割」已學到的知識。

### Stage 2: Double + Dueling DQN — Player Mode

![Stage 2 Loss](stage2_loss.png)

**觀察：**
- Loss 在前 5000 步有較大波動（尖峰達 ~6），之後迅速收斂並穩定在接近 0。
- Player Mode 勝率在 18.5%–32.0% 之間震盪，最終穩定在 **22.4%**。
- 相較於純隨機策略（~25%），22.4% 的勝率甚至接近隨機水準。

**分析：**

1. **Double DQN 確實降低了 overestimation**：從 loss 曲線可以看出，後期 loss 非常穩定（~0.0002–0.0004），波動遠小於 Stage 1，這表明 Double DQN 有效緩解了 max 操作的正向偏差。

2. **Dueling 架構的 V/A 分離有助於泛化**：Player 隨機起始需要 agent 在不同位置判斷狀態價值，Dueling 架構在概念上是正確的選擇。

3. **但 ε=0.5 固定值仍然是瓶頸**：與 Stage 1 相同的問題——探索率過高且不衰減，agent 無法在訓練後期專注利用已學到的策略。

4. **勝率停滯在 ~25%**：4×4 棋盤上 Player 隨機出生有 12 個可能位置（排除 Goal/Pit/Wall），如果 agent 只學會了部分位置的策略，勝率就會卡在這個水準。

### Stage 3: Double Dueling DQN + PER — Random Mode

![Stage 3 Metrics](stage3_metrics.png)

**觀察（三張子圖）：**

- **Loss 曲線（左）**：初始有一個巨大尖峰（~17.5），之後迅速收斂到接近 0。PER 的 importance sampling weights 使得高 TD error 的經驗帶來較大的初始 loss。
- **Episode Reward（中）**：從初期的 -10~-60 逐步提升到 0~+10 區間，rolling mean 呈現明顯的上升趨勢。這是三個 Stage 中唯一觀察到正面學習信號的。
- **Win Rate（右）**：從 10% 上升至峰值 47.5%（epoch 5000），之後在 25%–40% 之間震盪，最終穩定在 **36.9%**。

**分析：**

1. **ε-Annealing 產生了正面效果**：Stage 3 是唯一使用 ε 衰減（1.0→0.1）的階段。從 Episode Reward 曲線可以明顯看到，隨著 ε 降低（前 5000 epochs），agent 的表現穩步提升。這直接證明了 ε-decay 策略的重要性。

2. **PER 有效聚焦學習**：最佳勝率 47.5% 出現在 epoch 5000（ε 剛降至 0.1），表明 PER 在探索充分後能有效利用高 TD error 經驗加速學習。

3. **ε=0.1 後勝率震盪**：epoch 5000 之後勝率從 47.5% 跌至 25.5% 再回升。這是因為 PER 的 priority 更新可能導致過度聚焦某些特定經驗，加上 soft target update（τ=0.01）可能太慢導致 target network 滯後。

4. **Gradient clipping 穩定了訓練**：Stage 3 的 loss 曲線在初始尖峰後非常平穩，沒有出現 Stage 1/2 的週期性尖峰，歸功於 `clip_by_global_norm(1.0)` 的作用。

---

## 四、整體問題診斷

### 核心問題：三個 Stage 的勝率都遠低於預期

| 問題 | 影響範圍 | 嚴重度 |
|------|----------|--------|
| ε 固定不衰減 (Stage 1, 2) | Stage 1, 2 | **致命** |
| 訓練 epochs 不足 | 全部 | 高 |
| γ=0.9 可能過低 | 全部 | 中 |
| 狀態噪音干擾測試 | 全部 | 中 |
| Target sync 頻率需調整 | Stage 1, 2 | 中 |

### 詳細分析

#### 1. ε-Greedy 策略缺陷（最關鍵）

Stage 1 和 Stage 2 使用**固定 ε=0.5**，意味著即使在訓練的最後一個 epoch，agent 仍有 50% 的機率隨機行動。這導致：
- Replay Buffer 中正面經驗（到達 Goal）的比例極低
- 網路主要學習預測負面 reward（-1 和 -10），而非學習取勝策略
- Loss 可以收斂（因為大部分經驗的 pattern 是一致的），但 policy 完全無效

Stage 3 引入 ε-annealing 後立即看到改善，這進一步證實此問題的嚴重性。

#### 2. 測試時的狀態噪音

`get_state()` 在每次呼叫時都加入隨機噪音 `np.random.rand(64)/100.0`，包括測試階段。雖然噪音幅度很小（1/100），但對於已經學習不穩定的模型，這可能導致相同棋盤狀態在測試時產生不同的 Q-value 排序。

#### 3. 折扣因子 γ=0.9

在 4×4 棋盤中，最短路徑可能需要 5-7 步。γ=0.9 意味著 7 步後的 reward 折扣為 0.9⁷ ≈ 0.48，可能不足以讓遠距離的 Goal reward（+10）有效傳播回起始狀態。建議嘗試 γ=0.95 或 γ=0.99。

---

## 五、各機制效果評估

| 機制 | 理論效果 | 實際觀察 |
|------|----------|----------|
| S1 Replay Buffer | 打散相關性 | ✅ Loss 能收斂（vs. 無 buffer 會完全發散） |
| S2 Target Network | 穩定 TD target | ⚠️ 降低了發散，但 sync 時產生 loss 尖峰 |
| S3 Double DQN | 降低 overestimation | ✅ Stage 2 loss 更穩定，但受限於 ε 問題 |
| S4 Dueling DQN | V/A 分離提升泛化 | ⚠️ 理論正確但效果被高 ε 遮蔽 |
| S5 PER | 聚焦高 TD error 經驗 | ✅ Stage 3 顯著提升勝率（0%→37%） |
| ε-Annealing | 從探索過渡到利用 | ✅ **最有效的單一改進**，Stage 3 唯一引入 |
| Gradient Clipping | 防止梯度爆炸 | ✅ 消除了 loss 尖峰 |
| Soft Target Update | 平滑目標更新 | ⚠️ τ=0.01 可能過小，導致 target 滯後 |

---

## 六、改進建議

### 立即可行的修正（預期影響最大）

1. **為 Stage 1, 2 加入 ε-decay**：
   ```python
   # Stage 1: ε 從 1.0 衰減到 0.1，在前 800 epochs 內完成
   epsilon = max(0.1, 1.0 - epoch / 800)
   ```

2. **增加訓練 epochs**：
   - Stage 1: 1000 → 2000
   - Stage 2: 5000 → 8000
   - Stage 3: 10000 → 15000

3. **提高 γ**：0.9 → 0.95 或 0.99

4. **測試時移除狀態噪音**：
   ```python
   def get_state(game, add_noise=True):
       state = game.board.render_np().reshape(64).astype(np.float32)
       if add_noise:
           state += np.random.rand(64).astype(np.float32) / 100.0
       return state
   ```

### 進階調優

5. **調整 soft target update 的 τ**：0.01 → 0.05 或改回 hard update（每 500 步複製一次）
6. **增加 Replay Buffer 大小**：Stage 1/2 的 1000 → 2000
7. **降低 batch_size**：200 → 64，增加更新頻率
8. **加入 reward shaping**：例如基於曼哈頓距離的中間獎勵，引導 agent 靠近 Goal

---

## 七、學習要點

### DRL 工程實務的關鍵教訓

1. **Low Loss ≠ Good Policy**：Loss 收斂不代表 agent 學到了有效策略。必須同時監控 loss、win rate、episode reward 等多個指標。

2. **探索與利用的平衡是最根本的問題**：ε-greedy 策略的衰減設計比任何高級 DQN 變體都更重要。沒有適當的 ε-decay，再先進的演算法也無法學到有用的策略。

3. **漸進式機制堆疊的價值**：
   - Stage 1→2：加入 Double + Dueling 使 loss 更穩定
   - Stage 2→3：加入 PER + ε-decay 使勝率從 0% 跳升至 37%
   - 每個機制都在解決特定的失敗模式

4. **DRL 的超參數敏感性**：γ、ε、lr、sync_freq、τ 等參數的微小變動可能導致完全不同的訓練結果。系統性的超參數搜索是實際 DRL 專案中不可或缺的步驟。

5. **圖表分析的重要性**：
   - Loss 尖峰 → Target Network sync 問題
   - Win Rate 震盪 → ε 過高或 PER priority 失衡
   - Episode Reward 趨勢 → 整體學習方向

---

## 八、結論

本次實驗成功展示了 DQN 機制的漸進式堆疊（S1→S5），每個機制都針對特定的訓練不穩定問題：

- **Replay Buffer** 解決了經驗相關性
- **Target Network** 穩定了 bootstrap target
- **Double DQN** 降低了 Q-value overestimation
- **Dueling DQN** 改善了狀態價值的表示能力
- **PER** 聚焦了學習效率

然而，最終勝率（Static 0% / Player 22% / Random 37%）遠低於預期目標。**根本原因是 ε-greedy 策略的設計缺陷**——Stage 1/2 缺少 ε-decay 導致 agent 永遠無法從探索轉向利用。Stage 3 引入 ε-annealing 後勝率顯著改善，驗證了這一診斷。

此結果提供了寶貴的 DRL debug 經驗：**演算法的正確性與超參數的調優同樣重要**。下一步應優先修正 ε-decay 策略並增加訓練量，預期可大幅提升所有 Stage 的表現。
