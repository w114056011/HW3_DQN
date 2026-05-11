# HW3: DQN and its Variants — Progressive Implementation

> 使用 TensorFlow / tf.keras 漸進式實作 DQN 及其變體，依序挑戰 Gridworld 4×4 的三種難度模式。

---

## 專案總覽

本專案基於 [Deep Reinforcement Learning in Action](https://github.com/DeepReinforcementLearning/DeepReinforcementLearningInAction) (Chapter 3) 的 Gridworld 環境，將原書的 PyTorch 實作轉換為 **TensorFlow / tf.keras**，並以自訂 `tf.GradientTape` 訓練迴圈（不使用 `model.fit()`）逐步堆疊 DQN 機制。

### 作業對應

| 作業要求 | 對應實作 |
|----------|----------|
| HW3-1 (30%): Naive DQN for Static Mode | Stage 1 — Basic DQN + Replay Buffer + Target Network |
| HW3-2 (40%): Enhanced DQN for Player Mode | Stage 2 — Double DQN + Dueling DQN |
| HW3-3 (30%): Enhanced DQN for Random Mode + Training Tips | Stage 3 — PER + Gradient Clipping + Soft Update + ε-Annealing |

---

## 環境：Gridworld 4×4

4×4 的棋盤，包含四種棋子：

| 符號 | 名稱 | 說明 |
|:----:|------|------|
| `P` | Player | 玩家（agent 控制） |
| `+` | Goal | 目標（reward = +10） |
| `-` | Pit | 陷阱（reward = -10） |
| `W` | Wall | 牆壁（不可通過） |

```
Static mode 範例：
['+' '-' ' ' 'P']
[' ' 'W' ' ' ' ']
[' ' ' ' ' ' ' ']
[' ' ' ' ' ' ' ']
```

### 三種模式

| 模式 | 說明 | 狀態空間 |
|------|------|----------|
| **Static** | 所有棋子固定位置 | 1 種佈局 |
| **Player** | Goal/Pit/Wall 固定，Player 隨機起始 | ~12 種起始位置 |
| **Random** | 所有棋子每局隨機放置 | 數百種有效佈局 |

### 狀態與動作

- **State**: `board.render_np()` → shape `(4, 4, 4)` → flatten 為 64 維 float32 向量
- **Actions**: 4 個離散動作 — `{0: 'u', 1: 'd', 2: 'l', 3: 'r'}`
- **Rewards**: Goal = +10, Pit = −10, 每步 = −1
- **Max moves**: 每回合 50 步

---

## 專案結構

```
HW3_DQN/
├── GridBoard.py              # 棋盤渲染引擎（BoardPiece, GridBoard）
├── Gridworld.py              # 環境類別（static / player / random 三種模式）
├── hw3_dqn_all_stages.py     # 主程式：Stage 1 → 2 → 3 漸進式 DQN 實作
├── REPORT.md                 # 訓練結果分析報告
├── stage1_loss.png           # Stage 1 loss 曲線圖
├── stage2_loss.png           # Stage 2 loss 曲線圖
├── stage3_metrics.png        # Stage 3 loss / reward / win rate 三合一圖
└── README.md                 # 本檔案
```

### 檔案說明

| 檔案 | 來源 | 說明 |
|------|------|------|
| `GridBoard.py` | 原書 Chapter 3 | 定義 `BoardPiece`、`BoardMask`、`GridBoard` 類別，負責棋盤的繪製（ASCII `render()` 和數值 `render_np()`） |
| `Gridworld.py` | 原書 Chapter 3 | 定義 `Gridworld` 類別，封裝棋盤初始化（`initGridStatic` / `initGridPlayer` / `initGridRand`）、移動（`makeMove`）、獎勵（`reward`）等邏輯 |
| `hw3_dqn_all_stages.py` | 自行實作 | 單一整合腳本，包含所有 DQN 機制的漸進式實作（見下方詳細說明） |

---

## DQN 機制漸進堆疊

```
Stage 1 (Static)    Stage 2 (Player)    Stage 3 (Random)
─────────────────   ─────────────────   ─────────────────
S1 Replay Buffer    S1 Replay Buffer    S1 Replay Buffer
S2 Target Network   S2 Target Network   S2 Target Network
                    S3 Double DQN       S3 Double DQN
                    S4 Dueling DQN      S4 Dueling DQN
                                        S5 PER (SumTree)
                                        + Gradient Clipping
                                        + LR Scheduling
                                        + Soft Target Update
                                        + ε-Annealing
```

### 各機制說明

| 機制 | 解決的問題 | 核心做法 |
|------|-----------|----------|
| **S1 Replay Buffer** | 連續經驗相關性 | `deque(maxlen=N)` 儲存 `(s, a, r, s', done)`，隨機抽取 mini-batch |
| **S2 Target Network** | Moving target 不穩定 | 定期（或 soft）同步 online → target 網路的權重 |
| **S3 Double DQN** | Q-value overestimation | Online 網路選動作，Target 網路估值：`Q_target(s', argmax Q_online(s', ·))` |
| **S4 Dueling DQN** | 狀態價值與動作優勢耦合 | `Q(s,a) = V(s) + A(s,a) − mean(A)`，雙流架構 |
| **S5 PER** | 均勻抽樣浪費更新 | SumTree O(log n) 優先抽樣 + Importance Sampling 修正 |

---

## 網路架構

### Basic DQN（Stage 1）

```
Input(64) → Dense(150, ReLU) → Dense(100, ReLU) → Dense(4, Linear)
```

### Dueling DQN（Stage 2, 3）

```
Input(64) → Dense(128, ReLU) → Dense(128, ReLU)
                                  ├── Value:     Dense(64, ReLU) → Dense(1)   → V(s)
                                  └── Advantage: Dense(64, ReLU) → Dense(4)   → A(s,a)
                                  
Output: Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
```

---

## 超參數設定

| 參數 | Stage 1 | Stage 2 | Stage 3 |
|------|---------|---------|---------|
| Epochs | 1,000 | 5,000 | 10,000 |
| Replay 容量 | 1,000 | 1,000 | 5,000 |
| Batch size | 200 | 200 | 256 |
| γ (discount) | 0.9 | 0.9 | 0.9 |
| ε (exploration) | 0.5 (固定) | 0.5 (固定) | 1.0 → 0.1 (annealing) |
| Learning rate | 1e-3 | 1e-3 | 1e-3 → 1e-4 (decay) |
| Target sync | Hard, 每 500 步 | Hard, 每 500 步 | Soft τ=0.01, 每 50 步 |
| Gradient clipping | — | — | max_norm=1.0 |

---

## 快速開始

### 環境需求

- Python 3.8+
- TensorFlow 2.x
- NumPy
- Matplotlib

### 安裝

```bash
pip install tensorflow numpy matplotlib
```

### 執行

```bash
cd HW3_DQN
python hw3_dqn_all_stages.py
```

程式會依序執行三個 Stage，每個 Stage 結束後輸出勝率並儲存圖表：

| 輸出檔案 | 內容 |
|----------|------|
| `stage1_loss.png` | Stage 1 loss 曲線 |
| `stage2_loss.png` | Stage 2 loss 曲線 |
| `stage3_metrics.png` | Stage 3 loss + episode reward + win rate 三合一圖 |

---

## 訓練結果

| Stage | Mode | 最終勝率 | 最佳中途勝率 |
|-------|------|:--------:|:-----------:|
| 1 | Static | 0.0% | — |
| 2 | Player | 22.4% | 32.0% |
| 3 | Random | 36.9% | 47.5% |

> 詳細的結果分析、失敗原因診斷、改進建議請見 [REPORT.md](REPORT.md)。

### 圖表

**Stage 1 — Loss**
![Stage 1](stage1_loss.png)

**Stage 2 — Loss**
![Stage 2](stage2_loss.png)

**Stage 3 — Loss / Reward / Win Rate**
![Stage 3](stage3_metrics.png)

---

## 程式碼架構

`hw3_dqn_all_stages.py` 的主要組成：

```python
# 共用工具
get_state(game)                    # 棋盤 → 64 維向量
test_model(model, mode)            # 測試勝率
plot_metrics(losses, ...)          # 繪圖

# Stage 1 元件
class ReplayBuffer                 # S1: 經驗回放緩衝區
class DQNModel(tf.keras.Model)     # 基礎 DQN 網路
train_stage1()                     # 訓練迴圈（Static Mode）

# Stage 2 元件
class DuelingDQNModel(tf.keras.Model)  # S4: Dueling 架構
train_stage2()                     # 訓練迴圈（Player Mode, +S3 Double DQN）

# Stage 3 元件
class SumTree                      # S5: 優先級抽樣用資料結構
class PrioritizedReplayBuffer      # S5: PER 緩衝區
train_stage3()                     # 訓練迴圈（Random Mode, +穩定化技巧）
```

### 訓練迴圈核心（GradientTape 模式）

```python
with tf.GradientTape() as tape:
    q_vals = model(states, training=True)
    q_selected = tf.reduce_sum(q_vals * tf.one_hot(actions, 4), axis=1)
    
    # TD Target（Double DQN 版本）
    best_actions = tf.argmax(model(next_states), axis=1)
    q_next = target_model(next_states)
    q_next_selected = tf.reduce_sum(q_next * tf.one_hot(best_actions, 4), axis=1)
    td_target = rewards + gamma * q_next_selected * (1 - dones)
    
    loss = tf.reduce_mean(is_weights * tf.square(td_target - q_selected))

grads = tape.gradient(loss, model.trainable_variables)
grads, _ = tf.clip_by_global_norm(grads, max_norm)
optimizer.apply_gradients(zip(grads, model.trainable_variables))
```

---

## 參考資料

- **教科書**: Alex Zai & Brandon Brown, *Deep Reinforcement Learning in Action*, Manning, 2020
- **參考程式碼**: [DeepReinforcementLearningInAction — Chapter 3](https://github.com/DeepReinforcementLearning/DeepReinforcementLearningInAction/tree/master/Chapter%203)
- **DQN 原始論文**: Mnih et al., *Human-level control through deep reinforcement learning*, Nature, 2015
- **Double DQN**: van Hasselt et al., *Deep Reinforcement Learning with Double Q-learning*, AAAI, 2016
- **Dueling DQN**: Wang et al., *Dueling Network Architectures for Deep Reinforcement Learning*, ICML, 2016
- **PER**: Schaul et al., *Prioritized Experience Replay*, ICLR, 2016
