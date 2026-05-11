"""
================================================================================
HW3: DQN and its Variants — Progressive Implementation (TF/Keras)
================================================================================
Stage 1 (Static Mode)  : Basic DQN + Replay Buffer + Target Network
Stage 2 (Player Mode)  : + Double DQN + Dueling DQN
Stage 3 (Random Mode)  : + Prioritized Experience Replay + Stabilization Tricks

Environment: Gridworld 4×4 (from "Deep Reinforcement Learning in Action", Ch.3)
Framework:   TensorFlow / tf.keras with custom GradientTape training loops
================================================================================
"""

import os
import sys
import random
import numpy as np
import tensorflow as tf
from collections import deque
from matplotlib import pyplot as plt

# 確保可以 import 同目錄的 Gridworld
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from Gridworld import Gridworld

# 固定隨機種子（可重現）
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
tf.random.set_seed(SEED)

# ============================================================================
#  共用工具函式
# ============================================================================

ACTION_MAP = {0: 'u', 1: 'd', 2: 'l', 3: 'r'}


def get_state(game):
    """將 Gridworld 的 board 轉為 1-D float32 numpy array (64,)"""
    state = game.board.render_np().reshape(64).astype(np.float32)
    state += np.random.rand(64).astype(np.float32) / 100.0
    return state


def test_model(model, mode='static', num_games=1000, max_moves=50):
    """測試模型勝率"""
    wins = 0
    for _ in range(num_games):
        game = Gridworld(size=4, mode=mode)
        state = get_state(game)
        for _ in range(max_moves):
            q_values = model(state[np.newaxis, :], training=False)
            action_idx = int(tf.argmax(q_values[0]).numpy())
            game.makeMove(ACTION_MAP[action_idx])
            reward = game.reward()
            if reward != -1:  # terminal
                if reward > 0:
                    wins += 1
                break
    win_rate = wins / num_games
    return win_rate


def plot_metrics(losses, title, filename=None, win_rates=None):
    """繪製 loss 曲線（及可選的 win rate 曲線）"""
    fig, ax1 = plt.subplots(figsize=(10, 5))
    ax1.set_xlabel('Epoch')
    ax1.set_ylabel('Loss', color='tab:blue')
    ax1.plot(losses, alpha=0.3, color='tab:blue', label='raw loss')
    # smoothed
    if len(losses) > 50:
        kernel = 50
        smoothed = np.convolve(losses, np.ones(kernel)/kernel, mode='valid')
        ax1.plot(range(kernel-1, len(losses)), smoothed, color='tab:blue', label='smoothed loss')
    ax1.legend(loc='upper left')

    if win_rates is not None:
        ax2 = ax1.twinx()
        ax2.set_ylabel('Win Rate', color='tab:orange')
        ax2.plot(win_rates, color='tab:orange', label='win rate')
        ax2.set_ylim(0, 1.05)
        ax2.legend(loc='upper right')

    plt.title(title)
    plt.tight_layout()
    if filename:
        plt.savefig(filename, dpi=120)
        print(f"[INFO] 圖表已儲存: {filename}")
    plt.show()


# ############################################################################
# ############################################################################
#
#   STAGE 1 — Static Mode: Basic DQN + Replay Buffer + Target Network
#
# ############################################################################
# ############################################################################
"""
=== 環境難度分析 ===
Static mode: 所有棋子位置固定（Player 在 (0,3)，Goal 在 (0,0)，Pit 在 (0,1)，Wall 在 (1,1)）。
Agent 只需要記憶一條固定的最佳路徑即可穩定獲勝。這是最簡單的模式。

=== 訓練不穩定症狀（若不使用任何機制）===
1. 連續的遊戲經驗高度相關（consecutive correlated samples）→ Q 值劇烈震盪
2. TD target 隨著網路參數不斷變動（moving target problem）→ 訓練發散

=== 當前 DQN 弱點 ===
- Correlated sequential experience → 梯度方向偏差
- Bootstrap target instability → 自我追逐的目標值

=== 所需機制 ===
- S1 Replay Buffer: 打散經驗相關性，使 mini-batch 近似 i.i.d.
- S2 Target Network: 凍結目標 Q 網路，穩定 TD target

=== 跳過的機制 ===
- Double DQN: 固定佈局下 overestimation 不影響最優策略的發現
- Dueling DQN: 單一狀態無需分解 Value 和 Advantage
- PER: 均勻抽樣即足夠
"""


# ----- S1: Replay Buffer -----
class ReplayBuffer:
    """經驗回放緩衝區 — 打散時序相關性"""

    def __init__(self, capacity=1000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


# ----- Basic DQN Model -----
class DQNModel(tf.keras.Model):
    """基礎 DQN 網路: 64 → 150 → 100 → 4"""

    def __init__(self):
        super().__init__()
        self.dense1 = tf.keras.layers.Dense(150, activation='relu')
        self.dense2 = tf.keras.layers.Dense(100, activation='relu')
        self.out = tf.keras.layers.Dense(4, activation=None)

    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        return self.out(x)


def train_stage1(epochs=1000, mem_size=1000, batch_size=200,
                 gamma=0.9, epsilon=0.5, lr=1e-3,
                 sync_freq=500, max_moves=50):
    """
    Stage 1: Basic DQN 訓練 — Static Mode
    使用 Replay Buffer (S1) + Target Network (S2)
    """
    print("\n" + "="*70)
    print("  STAGE 1: Basic DQN for Static Mode")
    print("  Mechanisms: S1 (Replay Buffer) + S2 (Target Network)")
    print("="*70)

    # 建立 online 和 target 兩個網路
    model = DQNModel()
    target_model = DQNModel()
    # 初始化 weights（需先呼叫一次 forward）
    dummy = tf.zeros((1, 64))
    model(dummy)
    target_model(dummy)
    target_model.set_weights(model.get_weights())

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    replay = ReplayBuffer(capacity=mem_size)

    losses = []
    step_count = 0

    for epoch in range(epochs):
        game = Gridworld(size=4, mode='static')
        state = get_state(game)
        status = 1  # 1 = in progress
        mov = 0

        while status == 1:
            step_count += 1
            mov += 1

            # ε-greedy 動作選擇
            q_values = model(state[np.newaxis, :], training=False)
            if random.random() < epsilon:
                action_idx = np.random.randint(0, 4)
            else:
                action_idx = int(tf.argmax(q_values[0]).numpy())

            # 執行動作
            game.makeMove(ACTION_MAP[action_idx])
            next_state = get_state(game)
            reward = game.reward()

            # 判斷是否結束
            done = 0.0
            if reward != -1:
                done = 1.0
                status = 0
            if mov >= max_moves:
                status = 0

            # 存入 Replay Buffer (S1)
            replay.push(state, action_idx, reward, next_state, done)
            state = next_state

            # 訓練（需等 buffer 有足夠資料）
            if len(replay) >= batch_size:
                s, a, r, s2, d = replay.sample(batch_size)

                # GradientTape 訓練迴圈
                with tf.GradientTape() as tape:
                    q_vals = model(s, training=True)
                    q_selected = tf.reduce_sum(
                        q_vals * tf.one_hot(a, 4), axis=1
                    )
                    # 使用 Target Network (S2) 計算 TD target
                    q_next = target_model(s2, training=False)
                    max_q_next = tf.reduce_max(q_next, axis=1)
                    td_target = r + gamma * max_q_next * (1.0 - d)
                    td_target = tf.stop_gradient(td_target)

                    loss = tf.reduce_mean(tf.square(td_target - q_selected))

                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                losses.append(float(loss.numpy()))

            # 定期同步 Target Network (S2)
            if step_count % sync_freq == 0:
                target_model.set_weights(model.get_weights())

        if epoch % 200 == 0 and losses:
            print(f"  Epoch {epoch:4d} | Loss: {losses[-1]:.4f}")

    # 測試
    win_rate = test_model(model, mode='static')
    print(f"\n  [Stage 1 結果] Static Mode 勝率: {win_rate:.1%}")

    # 繪圖
    plot_metrics(losses, "Stage 1: Basic DQN — Static Mode Loss",
                 filename="stage1_loss.png")

    return model, losses


# ############################################################################
# ############################################################################
#
#   STAGE 2 — Player Mode: Double DQN + Dueling DQN
#
# ############################################################################
# ############################################################################
"""
=== 環境難度分析 ===
Player mode: Goal/Pit/Wall 位置固定，但 Player 隨機出生。
Agent 需要學會從不同起始位置走到 Goal 的通用策略，而非記憶單一路徑。

=== 訓練不穩定症狀 ===
使用 Stage 1 的 Basic DQN 訓練 player mode 時，會發現：
1. Q 值 overestimation — max 運算在不確定的 Q 估計中引入正向偏差。
   當起始位置多樣化後，Q 估計的方差增大，overestimation 更嚴重，
   導致 agent 在某些起始位置選到次優動作。
2. 所有動作共享相同的特徵表示，無法有效區分「狀態本身的好壞」
   和「在該狀態下特定動作的優勢」。

=== 所需機制 ===
- S3 Double DQN: 用 online network 選動作，用 target network 估值，
  解耦 selection 和 evaluation，降低 overestimation。
- S4 Dueling DQN: 將 Q(s,a) 分解為 V(s) + A(s,a)，
  讓網路更容易學習哪些狀態本身就有利/不利。

=== 跳過的機制 ===
- PER: Player 隨機起始已提供足夠的經驗多樣性，均勻抽樣仍然有效。
"""


# ----- S4: Dueling DQN Model -----
class DuelingDQNModel(tf.keras.Model):
    """
    Dueling DQN: Q(s,a) = V(s) + A(s,a) - mean(A(s,·))
    共享特徵層 → 分成 Value 和 Advantage 兩個 stream
    """

    def __init__(self):
        super().__init__()
        # 共享特徵層
        self.shared1 = tf.keras.layers.Dense(128, activation='relu')
        self.shared2 = tf.keras.layers.Dense(128, activation='relu')
        # Value stream: V(s)
        self.value_fc = tf.keras.layers.Dense(64, activation='relu')
        self.value_out = tf.keras.layers.Dense(1, activation=None)
        # Advantage stream: A(s,a)
        self.adv_fc = tf.keras.layers.Dense(64, activation='relu')
        self.adv_out = tf.keras.layers.Dense(4, activation=None)

    def call(self, x):
        shared = self.shared2(self.shared1(x))
        # Value stream
        value = self.value_out(self.value_fc(shared))         # (batch, 1)
        # Advantage stream
        advantage = self.adv_out(self.adv_fc(shared))         # (batch, 4)
        # 合併: Q = V + (A - mean(A))
        q_values = value + (advantage - tf.reduce_mean(advantage, axis=1, keepdims=True))
        return q_values


def train_stage2(epochs=5000, mem_size=1000, batch_size=200,
                 gamma=0.9, epsilon=0.5, lr=1e-3,
                 sync_freq=500, max_moves=50):
    """
    Stage 2: Double DQN + Dueling DQN 訓練 — Player Mode
    在 Stage 1 的基礎上加入 S3 (Double DQN) + S4 (Dueling DQN)
    """
    print("\n" + "="*70)
    print("  STAGE 2: Double DQN + Dueling DQN for Player Mode")
    print("  Mechanisms: S1 + S2 + S3 (Double DQN) + S4 (Dueling DQN)")
    print("="*70)

    model = DuelingDQNModel()    # S4: Dueling 架構
    target_model = DuelingDQNModel()
    dummy = tf.zeros((1, 64))
    model(dummy)
    target_model(dummy)
    target_model.set_weights(model.get_weights())

    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)
    replay = ReplayBuffer(capacity=mem_size)

    losses = []
    win_rate_history = []
    step_count = 0

    for epoch in range(epochs):
        game = Gridworld(size=4, mode='player')
        state = get_state(game)
        status = 1
        mov = 0

        while status == 1:
            step_count += 1
            mov += 1

            q_values = model(state[np.newaxis, :], training=False)
            if random.random() < epsilon:
                action_idx = np.random.randint(0, 4)
            else:
                action_idx = int(tf.argmax(q_values[0]).numpy())

            game.makeMove(ACTION_MAP[action_idx])
            next_state = get_state(game)
            reward = game.reward()

            done = 0.0
            if reward != -1:
                done = 1.0
                status = 0
            if mov >= max_moves:
                status = 0

            replay.push(state, action_idx, reward, next_state, done)
            state = next_state

            if len(replay) >= batch_size:
                s, a, r, s2, d = replay.sample(batch_size)

                with tf.GradientTape() as tape:
                    q_vals = model(s, training=True)
                    q_selected = tf.reduce_sum(
                        q_vals * tf.one_hot(a, 4), axis=1
                    )

                    # === S3: Double DQN ===
                    # 用 online network 選擇最佳動作
                    q_next_online = model(s2, training=False)
                    best_actions = tf.argmax(q_next_online, axis=1)
                    # 用 target network 評估該動作的 Q 值
                    q_next_target = target_model(s2, training=False)
                    q_next_selected = tf.reduce_sum(
                        q_next_target * tf.one_hot(best_actions, 4), axis=1
                    )

                    td_target = r + gamma * q_next_selected * (1.0 - d)
                    td_target = tf.stop_gradient(td_target)

                    loss = tf.reduce_mean(tf.square(td_target - q_selected))

                grads = tape.gradient(loss, model.trainable_variables)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                losses.append(float(loss.numpy()))

            if step_count % sync_freq == 0:
                target_model.set_weights(model.get_weights())

        # 每 500 epoch 記錄一次勝率
        if epoch % 500 == 0:
            wr = test_model(model, mode='player', num_games=200)
            win_rate_history.append(wr)
            if losses:
                print(f"  Epoch {epoch:5d} | Loss: {losses[-1]:.4f} | "
                      f"Player Win Rate: {wr:.1%}")

    # 最終測試
    win_rate = test_model(model, mode='player')
    print(f"\n  [Stage 2 結果] Player Mode 勝率: {win_rate:.1%}")

    # 繪圖
    plot_metrics(losses, "Stage 2: Double + Dueling DQN — Player Mode Loss",
                 filename="stage2_loss.png")

    return model, losses


# ############################################################################
# ############################################################################
#
#   STAGE 3 — Random Mode: Prioritized Experience Replay + Stabilization
#
# ############################################################################
# ############################################################################
"""
=== 環境難度分析 ===
Random mode: 每一局所有棋子（Player, Goal, Pit, Wall）都隨機放置。
狀態空間變異極大，agent 必須學會通用的導航策略。

=== 訓練不穩定症狀 ===
使用 Stage 2 的 Double + Dueling DQN 訓練 random mode 時：
1. Loss 劇烈震盪 — 因為某些 board 配置比其他的困難得多。
2. 勝率停滯在 ~70-80% — 罕見但重要的困難局面被 uniform replay 低估。
3. 均勻抽樣浪費大量訓練步驟在已經學會的簡單 transition 上。

=== 當前 DQN 弱點 ===
- Uniform replay 無法區分「有用」和「冗餘」的經驗
- 罕見的高 TD error transition（通常是失敗案例）被嚴重 undersampled

=== 所需機制 ===
- S5 Prioritized Experience Replay (PER):
  優先抽取 TD error 大的經驗，讓 agent 聚焦於尚未學好的 transition。
  使用 importance sampling weights 修正抽樣偏差。
- 穩定化技巧:
  - Gradient clipping: 防止大 TD error 造成的梯度爆炸
  - Learning rate scheduling: 後期微調用較小學習率
  - Soft target update: 更平滑的 target network 更新
"""


# ----- S5: Prioritized Experience Replay (SumTree + PER Buffer) -----
class SumTree:
    """
    SumTree 資料結構：用於 O(log n) 優先級抽樣。
    葉節點存放 priority，內部節點存放子樹的 priority 總和。
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self.data = [None] * capacity
        self.write_idx = 0
        self.size = 0

    def _propagate(self, idx, change):
        parent = (idx - 1) // 2
        self.tree[parent] += change
        if parent != 0:
            self._propagate(parent, change)

    def _retrieve(self, idx, s):
        left = 2 * idx + 1
        right = left + 1
        if left >= len(self.tree):
            return idx
        if s <= self.tree[left]:
            return self._retrieve(left, s)
        else:
            return self._retrieve(right, s - self.tree[left])

    def total(self):
        return self.tree[0]

    def add(self, priority, data):
        tree_idx = self.write_idx + self.capacity - 1
        self.data[self.write_idx] = data
        self.update(tree_idx, priority)
        self.write_idx = (self.write_idx + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def update(self, tree_idx, priority):
        change = priority - self.tree[tree_idx]
        self.tree[tree_idx] = priority
        self._propagate(tree_idx, change)

    def get(self, s):
        idx = self._retrieve(0, s)
        data_idx = idx - self.capacity + 1
        return idx, self.tree[idx], self.data[data_idx]


class PrioritizedReplayBuffer:
    """
    Prioritized Experience Replay Buffer。
    - priority = |TD error|^α + ε
    - 使用 importance sampling weights 修正偏差
    """
    PER_EPSILON = 1e-5
    PER_ALPHA = 0.6       # priority exponent
    PER_BETA_START = 0.4  # IS exponent (anneals → 1.0)
    PER_BETA_END = 1.0

    def __init__(self, capacity=5000, beta_anneal_steps=10000):
        self.tree = SumTree(capacity)
        self.capacity = capacity
        self.beta_anneal_steps = beta_anneal_steps
        self._step = 0

    @property
    def beta(self):
        fraction = min(self._step / max(self.beta_anneal_steps, 1), 1.0)
        return self.PER_BETA_START + fraction * (self.PER_BETA_END - self.PER_BETA_START)

    def push(self, state, action, reward, next_state, done):
        # 新資料給予最高 priority，確保至少被抽到一次
        max_priority = max(self.tree.tree[-self.capacity:].max(), 1.0)
        self.tree.add(max_priority, (state, action, reward, next_state, done))

    def sample(self, batch_size):
        self._step += 1
        indices = []
        priorities = []
        batch = []
        segment = self.tree.total() / batch_size

        for i in range(batch_size):
            low = segment * i
            high = segment * (i + 1)
            s = np.random.uniform(low, high)
            idx, priority, data = self.tree.get(s)
            if data is None:
                # fallback: retry
                s = np.random.uniform(0, self.tree.total())
                idx, priority, data = self.tree.get(s)
            indices.append(idx)
            priorities.append(priority)
            batch.append(data)

        states, actions, rewards, next_states, dones = zip(*batch)

        # Importance Sampling weights
        priorities = np.array(priorities, dtype=np.float64) + self.PER_EPSILON
        sampling_probs = priorities / (self.tree.total() + self.PER_EPSILON)
        n = self.tree.size
        is_weights = (n * sampling_probs) ** (-self.beta)
        is_weights /= is_weights.max()  # normalize

        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int32),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
            np.array(is_weights, dtype=np.float32),
            indices,
        )

    def update_priorities(self, indices, td_errors):
        for idx, td_err in zip(indices, td_errors):
            priority = (abs(td_err) + self.PER_EPSILON) ** self.PER_ALPHA
            self.tree.update(idx, priority)

    def __len__(self):
        return self.tree.size


def train_stage3(epochs=10000, mem_size=5000, batch_size=256,
                 gamma=0.9, epsilon_start=1.0, epsilon_end=0.1,
                 epsilon_decay_steps=5000,
                 lr_start=1e-3, lr_end=1e-4,
                 sync_freq=50, tau=0.01, max_moves=50,
                 max_grad_norm=1.0):
    """
    Stage 3: Double Dueling DQN + PER + Stabilization — Random Mode

    穩定化技巧:
    - Gradient clipping (max_grad_norm=1.0)
    - Learning rate exponential decay
    - Soft target update (τ=0.01)
    - Epsilon annealing (1.0 → 0.1)
    """
    print("\n" + "="*70)
    print("  STAGE 3: Double Dueling DQN + PER for Random Mode")
    print("  Mechanisms: S1 + S2 + S3 + S4 + S5 (PER) + Stabilization")
    print("="*70)

    model = DuelingDQNModel()
    target_model = DuelingDQNModel()
    dummy = tf.zeros((1, 64))
    model(dummy)
    target_model(dummy)
    target_model.set_weights(model.get_weights())

    # Learning rate scheduling
    lr_schedule = tf.keras.optimizers.schedules.ExponentialDecay(
        initial_learning_rate=lr_start,
        decay_steps=epochs * 5,   # 大約等於總 step 數的估計
        decay_rate=(lr_end / lr_start) ** (1.0),  # 最終衰減到 lr_end
        staircase=False,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr_schedule)

    # PER buffer (S5)
    replay = PrioritizedReplayBuffer(capacity=mem_size,
                                     beta_anneal_steps=epochs)

    losses = []
    win_rate_history = []
    episode_rewards = []
    step_count = 0

    for epoch in range(epochs):
        game = Gridworld(size=4, mode='random')
        state = get_state(game)
        status = 1
        mov = 0
        total_reward = 0.0

        # Epsilon annealing
        epsilon = max(
            epsilon_end,
            epsilon_start - (epsilon_start - epsilon_end) * epoch / epsilon_decay_steps
        )

        while status == 1:
            step_count += 1
            mov += 1

            q_values = model(state[np.newaxis, :], training=False)
            if random.random() < epsilon:
                action_idx = np.random.randint(0, 4)
            else:
                action_idx = int(tf.argmax(q_values[0]).numpy())

            game.makeMove(ACTION_MAP[action_idx])
            next_state = get_state(game)
            reward = game.reward()
            total_reward += reward

            done = 0.0
            if reward != -1:
                done = 1.0
                status = 0
            if mov >= max_moves:
                status = 0

            # PER: push with max priority (S5)
            replay.push(state, action_idx, reward, next_state, done)
            state = next_state

            if len(replay) >= batch_size:
                s, a, r, s2, d, is_weights, tree_indices = replay.sample(batch_size)

                with tf.GradientTape() as tape:
                    q_vals = model(s, training=True)
                    q_selected = tf.reduce_sum(
                        q_vals * tf.one_hot(a, 4), axis=1
                    )

                    # Double DQN (S3)
                    q_next_online = model(s2, training=False)
                    best_actions = tf.argmax(q_next_online, axis=1)
                    q_next_target = target_model(s2, training=False)
                    q_next_selected = tf.reduce_sum(
                        q_next_target * tf.one_hot(best_actions, 4), axis=1
                    )

                    td_target = r + gamma * q_next_selected * (1.0 - d)
                    td_target = tf.stop_gradient(td_target)

                    td_error = td_target - q_selected

                    # PER: 加權 loss (S5)
                    is_weights_tf = tf.constant(is_weights, dtype=tf.float32)
                    loss = tf.reduce_mean(is_weights_tf * tf.square(td_error))

                # Gradient clipping（穩定化）
                grads = tape.gradient(loss, model.trainable_variables)
                grads, _grad_norm = tf.clip_by_global_norm(grads, max_grad_norm)
                optimizer.apply_gradients(zip(grads, model.trainable_variables))
                losses.append(float(loss.numpy()))

                # 更新 PER priorities (S5)
                td_errors_np = td_error.numpy()
                replay.update_priorities(tree_indices, td_errors_np)

            # Soft target update（穩定化）
            if step_count % sync_freq == 0:
                online_weights = model.get_weights()
                target_weights = target_model.get_weights()
                new_weights = [
                    tau * ow + (1.0 - tau) * tw
                    for ow, tw in zip(online_weights, target_weights)
                ]
                target_model.set_weights(new_weights)

        episode_rewards.append(total_reward)

        # 每 1000 epoch 記錄一次
        if epoch % 1000 == 0:
            wr = test_model(model, mode='random', num_games=200)
            win_rate_history.append(wr)
            if losses:
                print(f"  Epoch {epoch:5d} | Loss: {losses[-1]:.4f} | "
                      f"ε: {epsilon:.3f} | Random Win Rate: {wr:.1%}")

    # 最終測試
    win_rate = test_model(model, mode='random')
    print(f"\n  [Stage 3 結果] Random Mode 勝率: {win_rate:.1%}")

    # 也在其他模式測試，驗證泛化
    wr_static = test_model(model, mode='static')
    wr_player = test_model(model, mode='player')
    print(f"  [交叉測試] Static: {wr_static:.1%} | Player: {wr_player:.1%} | Random: {win_rate:.1%}")

    # 繪圖
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Loss
    axes[0].plot(losses, alpha=0.2, color='tab:blue')
    if len(losses) > 100:
        kernel = 100
        smoothed = np.convolve(losses, np.ones(kernel)/kernel, mode='valid')
        axes[0].plot(range(kernel-1, len(losses)), smoothed, color='tab:blue')
    axes[0].set_title('Loss')
    axes[0].set_xlabel('Training Step')

    # Episode Reward (rolling mean)
    axes[1].plot(episode_rewards, alpha=0.2, color='tab:green')
    if len(episode_rewards) > 100:
        kernel = 100
        smoothed_r = np.convolve(episode_rewards, np.ones(kernel)/kernel, mode='valid')
        axes[1].plot(range(kernel-1, len(episode_rewards)), smoothed_r, color='tab:green')
    axes[1].set_title('Episode Reward')
    axes[1].set_xlabel('Episode')

    # Win Rate
    if win_rate_history:
        axes[2].plot([i*1000 for i in range(len(win_rate_history))],
                     win_rate_history, 'o-', color='tab:orange')
    axes[2].set_title('Win Rate (Random Mode)')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylim(0, 1.05)

    plt.suptitle("Stage 3: Double Dueling DQN + PER — Random Mode", fontsize=14)
    plt.tight_layout()
    plt.savefig("stage3_metrics.png", dpi=120)
    print(f"[INFO] 圖表已儲存: stage3_metrics.png")
    plt.show()

    return model, losses


# ############################################################################
#  MAIN — 依序執行三個 Stage
# ############################################################################

if __name__ == '__main__':
    print("="*70)
    print("  HW3: DQN Progressive Implementation")
    print("  Static → Player → Random")
    print("="*70)

    # --- Stage 1 ---
    model1, losses1 = train_stage1(epochs=1000)

    # --- Stage 2 ---
    model2, losses2 = train_stage2(epochs=5000)

    # --- Stage 3 ---
    model3, losses3 = train_stage3(epochs=10000)

    print("\n" + "="*70)
    print("  所有 Stage 訓練完成！")
    print("="*70)
