# trainer.py 逐行详细解释

> **背景**：这个文件实现了 HyperComm 项目的**训练器（Trainer）**，负责：
> 1. **与环境交互**：运行 episode，收集 (状态, 动作, 奖励) 的轨迹数据
> 2. **计算梯度**：把收集到的轨迹数据转化为 Actor-Critic 损失，反向传播求梯度
> 3. **更新参数**：调用优化器（RMSprop）用梯度更新策略网络参数
>
> 整体训练循环：`train_batch` → `run_batch` → `get_episode` → 策略网络前向传播  
> 对应强化学习框架：**REINFORCE with Baseline（Actor-Critic）**

---

## 第 1-10 行：导入库

```python
1  | from collections import namedtuple    # 命名元组，用于定义 Transition 数据结构
2  | from inspect import getargspec        # 函数内省，检查 env.reset() 是否接受 epoch 参数
3  | import numpy as np                    # NumPy，处理 reward/mask 等 numpy 数组
4  | import torch                          # PyTorch 核心库（张量操作）
5  | from torch import optim              # 优化器模块（RMSprop, Adam 等）
6  | import torch.nn as nn               # 神经网络模块（本文件中未直接使用但惯例导入）
7  | from utils import *                  # 项目工具函数（merge_stat 等）
8  | from action_utils import *           # 动作相关工具（select_action, translate_action 等）
9  | import itertools                     # 迭代工具（本文件中实际未使用）
10 | from torch.optim.lr_scheduler import StepLR
   # 步进学习率调度器：每隔 step_size 个 epoch，将 lr 乘以 gamma
```

---

## 第 12-13 行：Transition 命名元组

```python
12 | Transition = namedtuple('Transition', (
       'state',           # 当前时刻观测 [n_agents, obs_size]
       'action',          # 执行的动作 [n_agents, dim_actions]
       'action_out',      # 策略网络输出的动作分布（log 概率）
       'value',           # Critic 估计的状态价值 [n_agents, 1]
       'episode_mask',    # 回合结束标志（done=0, 未结束=1）
       'episode_mini_mask', # 单个智能体完成任务的标志
       'next_state',      # 下一时刻观测
       'reward',          # 获得的奖励 [n_agents]
       'misc'             # 杂项信息（如 alive_mask）
   ))

13 | # Transition = namedtuple('Transition', (..., 'entropy_loss'))
   # 注释掉的版本：曾计划把 entropy_loss 也存入每步 Transition，后来改为在
   # compute_grad 中统一计算，避免每步 Transition 内存开销
```

**说明**：
- `namedtuple` 让代码更可读：`batch.reward` 比 `batch[7]` 更直观
- 每个 Transition 代表**一个时间步的所有数据**
- 多个 Transition 串联成 episode（一局游戏的完整轨迹）

---

# Trainer 类

## 第 15-30 行：`__init__()` - 初始化训练器

```python
15 | class Trainer(object):               # 注意：继承 object 而非 nn.Module
                                           # Trainer 本身不是神经网络，不需要 nn.Module
16 |     def __init__(self, args, policy_net, env):
          # 参数：
          #   args: 命令行参数（学习率、折扣因子、智能体数量等所有超参数）
          #   policy_net: 策略网络（HyperComm 模型），即 Actor-Critic 网络
          #   env: 环境对象（predator_prey / traffic_junction 等）

17 |         self.args = args              # 保存超参数
18 |         self.policy_net = policy_net  # 保存策略网络（Actor-Critic）
19 |         self.env = env                # 保存环境对象
20 |         self.display = False          # 是否可视化渲染（调试用，默认关闭）
21 |         self.last_step = False        # 是否是当前 batch 的最后一步（用于控制可视化）

22 |         self.optimizer = optim.RMSprop(policy_net.parameters(),
23 |             lr = args.lrate, alpha=0.97, eps=1e-6)
          # RMSprop 优化器：
          #   - policy_net.parameters(): 优化策略网络的所有参数
          #   - lr=args.lrate: 学习率（如 0.001）
          #   - alpha=0.97: 梯度平方的 moving average 衰减系数
          #   - eps=1e-6: 数值稳定项，防止除以零
          # 选择 RMSprop 而非 Adam 的原因：在强化学习中 RMSprop 更稳定

24 |         self.params = [p for p in self.policy_net.parameters()]
          # 保存所有参数的列表引用，用于后续手动梯度裁剪（除以步骤数）

25 |         self.scheduler = StepLR(self.optimizer, step_size=1, gamma=0.99)
          # 学习率调度器：每个 epoch 后，lr = lr * 0.99（指数衰减）
          # step_size=1：每 1 个 epoch 衰减一次
          # gamma=0.99：衰减系数（很温和的衰减）

28 |         self.device = torch.device('cuda', index=args.gpu) \
               if args.gpu >= 0 and torch.cuda.is_available() \
               else torch.device('cpu')
          # 设备选择：
          #   - args.gpu >= 0 且 CUDA 可用 → 使用指定编号的 GPU
          #   - 否则 → 使用 CPU
          # 注意：index=args.gpu 指定具体的 GPU 编号（多 GPU 环境中）
```

---

# 第一个核心方法：`get_episode()`

## 第 32-45 行：`get_episode()` - 初始化和环境重置

```python
32 | def get_episode(self, epoch):
      # 运行完整的一局（episode）游戏，收集轨迹数据
      # 返回：(episode, stat)
      #   episode: Transition 列表，每个元素是一个时间步的数据
      #   stat: 统计字典（总奖励、步骤数等）

33 |     episode = []                      # 存储本局所有时间步的 Transition

34 |     reset_args = getargspec(self.env.reset).args
      # 用函数内省检查 env.reset() 的参数列表
      # getargspec: 获取函数的参数名列表

35 |     if 'epoch' in reset_args:         # 如果 reset() 支持 epoch 参数
36 |         state = self.env.reset(epoch) # 传入 epoch（某些环境根据训练阶段改变难度）
37 |     else:
38 |         state = self.env.reset()      # 普通重置，忽略 epoch

39 |     state = state.to(self.device)     # 将观测张量移到目标设备（CPU/GPU）

40 |     should_display = self.display and self.last_step
      # 只有在 display=True 且是最后一步时才渲染
      # 双重条件防止每步都渲染导致性能下降

42 |     if should_display:
43 |         self.env.display()            # 渲染环境（可视化）

44 |     stat = dict()                     # 统计字典，记录总奖励、步骤数等
45 |     info = dict()                     # 环境额外信息字典（alive_mask 等）
46 |     switch_t = -1                     # 未使用的变量（历史遗留）

48 |     prev_hid = torch.zeros(1, self.args.nagents, self.args.hid_size, device=self.device)
      # 初始化 LSTM 隐状态为全零
      # shape: [1, n_agents, hid_size]（在 t=0 时会被 init_hidden() 替换）
```

---

## 第 50-96 行：`get_episode()` - 主循环（时间步推进）

```python
50 |     for t in range(self.args.max_steps):   # 最多运行 max_steps 步
51 |         misc = dict()                       # 每步的附加信息

53 |         if t == 0:
54 |             prev_hid = self.policy_net.init_hidden(batch_size=state.shape[0])
              # 第一步时用策略网络的 init_hidden() 初始化 LSTM 隐状态
              # batch_size=state.shape[0]：并行环境数量（通常为 1）
              # 返回 (h_0, c_0)，即 LSTM 的初始 hidden_state 和 cell_state
              # 注意：init_hidden 在 t=0 时调用，保证每局开始状态纯净

56 |         x = [state, prev_hid]              # 构造策略网络的输入列表
57 |         action_out, value, prev_hid = self.policy_net(x, info)
              # 策略网络前向传播：
              #   输入：[state, prev_hid] 和 info
              #   输出：
              #     action_out: 动作分布（每个动作头的 log 概率）
              #     value: Critic 估计的状态价值
              #     prev_hid: 更新后的 LSTM 隐状态 (h_t, c_t)

59 |         if (t + 1) % self.args.detach_gap == 0:
60 |             prev_hid = (prev_hid[0].detach(), prev_hid[1].detach())
              # 每隔 detach_gap 步，截断梯度传播（TBPTT: Truncated BPTT）
              # .detach(): 从计算图中分离，不再追踪梯度
              # 目的：防止梯度在过长时间序列中累积导致内存溢出或梯度消失/爆炸
              # TBPTT = Truncated Backpropagation Through Time（截断时间反向传播）
```

**TBPTT 示意图**：

```
t=0  t=1  t=2  t=3  t=4  t=5  t=6  ...  t=detach_gap
 ←────────────────────────────────── 正常反向传播
                                      ↑ .detach() 截断
```

```python
63 |         action = select_action(self.args, action_out)
              # 根据动作分布采样具体动作（探索）
              # select_action: 从 log_prob 分布中采样，返回离散动作索引

64 |         action, actual = translate_action(self.args, self.env, action)
              # 将抽象动作索引转换为环境可接受的格式
              # actual: 实际传给 env.step() 的动作格式

65 |         next_state, reward, done, info = self.env.step(actual)
              # 执行动作，环境返回：
              #   next_state: 下一状态观测
              #   reward: 奖励（[n_agents] 数组）
              #   done: 是否结束（bool）
              #   info: 附加信息字典（alive_mask, is_completed 等）
```

---

## 第 67-95 行：`get_episode()` - 处理奖励和掩码

```python
67 |         if 'alive_mask' in info:
68 |             misc['alive_mask'] = info['alive_mask'].reshape(reward.shape)
              # 从环境获取存活掩码（1=存活 / 0=已死亡/完成）
              # 存活掩码用于屏蔽已死亡智能体的损失
69 |         else:
70 |             misc['alive_mask'] = np.ones_like(reward)
              # 没有存活信息时，默认所有智能体都存活

72 |         stat['reward'] = stat.get('reward', 0) + reward[:self.args.nfriendly]
              # 累积友方智能体的奖励到统计字典
              # [:nfriendly]: 只统计友方（某些环境包含敌方智能体）

73 |         if hasattr(self.args, 'enemy_comm') and self.args.enemy_comm:
74 |             stat['enemy_reward'] = stat.get('enemy_reward', 0) + reward[self.args.nfriendly:]
              # 如果启用了敌方通信，也统计敌方奖励

76 |         done = done or t == self.args.max_steps - 1
              # 两种结束条件：
              # 1. 环境返回 done=True（任务成功/失败）
              # 2. 到达最大时间步数（强制终止）

78 |         episode_mask = np.ones(reward.shape)    # 默认：回合未结束，掩码为 1
79 |         episode_mini_mask = np.ones(reward.shape) # 默认：所有智能体未完成

81 |         if done:
82 |             episode_mask = np.zeros(reward.shape)   # 回合结束：掩码置 0
              # episode_mask=0 告诉折扣回报计算：这步之后没有未来奖励
83 |         else:
84 |             if 'is_completed' in info:
85 |                 episode_mini_mask = 1 - info['is_completed'].reshape(-1)
                  # is_completed=1 表示该智能体已完成子任务
                  # episode_mini_mask = 1 - is_completed
                  # 已完成的智能体：mini_mask=0（不再累积奖励）
                  # 未完成的智能体：mini_mask=1（继续累积奖励）

88 |         trans = Transition(state, action, action_out, value, episode_mask,
                  episode_mini_mask, next_state, reward, misc)
              # 打包当前时间步所有数据为 Transition 命名元组

89 |         episode.append(trans)          # 加入本局轨迹列表
90 |         state = next_state             # 推进到下一时间步
91 |         if done:
92 |             break                      # 游戏结束，退出循环
```

**掩码用途总结**：

| 掩码 | 含义 | 值=1 时 | 值=0 时 |
|------|------|---------|---------|
| `episode_mask` | 回合是否继续 | 未结束，有未来值 | 已结束，无未来值 |
| `episode_mini_mask` | 单智能体是否仍活跃 | 仍在追求目标 | 已完成子任务 |
| `alive_mask` | 智能体是否存活 | 存活，损失有效 | 已死亡，损失屏蔽 |

---

## 第 93-107 行：`get_episode()` - 结束后处理

```python
93 |     stat['num_steps'] = t + 1         # 记录本局实际运行了多少步
94 |     stat['steps_taken'] = stat['num_steps']  # 别名（历史兼容）

96 |     if hasattr(self.env, 'reward_terminal'):
97 |         reward = self.env.reward_terminal()
          # 某些环境在整局结束后还有额外的"终局奖励"
          # 例如：完成任务时的额外奖励，或超时惩罚

98 |         episode[-1] = episode[-1]._replace(reward = episode[-1].reward + reward)
          # 将终局奖励加到最后一步的奖励上
          # _replace(): 命名元组的"修改"方法（命名元组不可变，返回新对象）

103 |    if hasattr(self.env, 'get_stat'):
104 |        merge_stat(self.env.get_stat(), stat)
          # 如果环境提供额外统计信息（如成功率），合并到 stat 字典
          # merge_stat: 将两个 stat 字典合并（累加同名字段）

105 |    return (episode, stat)
          # 返回：
          #   episode: Transition 列表（完整轨迹）
          #   stat: 统计字典
```

---

# 第二个核心方法：`compute_grad()`

## 第 109-131 行：`compute_grad()` - 数据准备

```python
109 | def compute_grad(self, batch):
       # 从 batch 中计算梯度并反向传播
       # batch: 多个 episode 合并后的 Transition 命名元组（每个字段是列表）
       # 返回：stat 字典（各种损失值）

110 |     stat = dict()

112 |     num_actions = self.args.num_actions   # 每个动作头的离散动作数
113 |     dim_actions = self.args.dim_actions   # 动作头数量（e.g., 1）

115 |     n = self.args.nagents                 # 智能体数量
116 |     batch_size = len(batch.state)         # batch 中的时间步总数

118 |     rewards = torch.tensor(batch.reward, device=self.device)
          # 奖励张量: [batch_size, n]

120 |     episode_masks = torch.tensor(batch.episode_mask, device=self.device)
          # 回合掩码: [batch_size, n]

122 |     episode_mini_masks = torch.tensor(batch.episode_mini_mask, device=self.device)
          # 小掩码: [batch_size, n]

123 |     actions = torch.tensor(batch.action, device=self.device)
124 |     actions = actions.transpose(1, 2).view(-1, n, dim_actions)
          # 动作重塑: [batch_size, n, dim_actions]

125 |     values = torch.cat(batch.value, dim=0)
          # 拼接所有时间步的价值估计: [batch_size, n, 1]

126 |     action_out = list(zip(*batch.action_out))
127 |     action_out = [torch.cat(a, dim=0) for a in action_out]
          # 整理动作输出：
          # zip(*batch.action_out): 按动作头分组
          # torch.cat: 拼接所有时间步，每个头: [(batch_size*n) x num_actions_i]

129 |     alive_masks = torch.tensor(
               np.concatenate([item['alive_mask'] for item in batch.misc]),
               device=self.device).view(-1)
          # 从 misc 提取所有时间步的 alive_mask，展平为一维: [batch_size * n]
```

---

## 第 131-151 行：`compute_grad()` - 计算折扣回报

```python
131 |     coop_returns = torch.empty(batch_size, n, device=self.device)
          # 协作回报：所有智能体共享同一均值奖励
132 |     ncoop_returns = torch.empty(batch_size, n, device=self.device)
          # 非协作回报：每个智能体只看自己的奖励

133 |     returns = torch.empty(batch_size, n, device=self.device)
          # 最终加权混合回报
134 |     deltas = torch.empty(batch_size, n, device=self.device)
          # 未使用（历史遗留），用于 GAE（广义优势估计）推导
135 |     advantages = torch.empty(batch_size, n, device=self.device)
          # 优势函数: A(s,a) = R(s,a) - V(s)

136 |     values = values.view(batch_size, n)   # 重塑: [batch_size, n]

138 |     prev_coop_return = 0
139 |     prev_ncoop_return = 0
140 |     prev_value = 0
141 |     prev_advantage = 0
          # 初始化"下一时刻"的回报为 0（episode 结束后没有未来奖励）

143 |     for i in reversed(range(rewards.size(0))):
          # 从最后一步向前遍历（倒序计算折扣回报，标准 TD/MC 做法）

144 |         coop_returns[i] = rewards[i] + self.args.gamma * prev_coop_return * episode_masks[i]
          # 协作回报（共享奖励）：每个智能体看到所有人的奖励
          # R_t = r_t + γ * R_{t+1} * mask_t
          # episode_masks[i]=0 时（done），γ * R_{t+1} 被截断（正确边界条件）
          # 注意：这里 rewards[i] 对所有智能体是同一个团队奖励

145 |         ncoop_returns[i] = rewards[i] + self.args.gamma * prev_ncoop_return \
                  * episode_masks[i] * episode_mini_masks[i]
          # 非协作回报（个体奖励）：额外乘以 episode_mini_mask
          # 当某智能体完成子任务后（mini_mask=0），停止累积未来奖励
          # 用于处理"部分完成"场景（如 traffic_junction 中先到达目标的车）

147 |         prev_coop_return = coop_returns[i].clone()
148 |         prev_ncoop_return = ncoop_returns[i].clone()
          # .clone() 防止 in-place 操作影响计算图

150 |         returns[i] = (self.args.mean_ratio * coop_returns[i].mean()) \
                   + ((1 - self.args.mean_ratio) * ncoop_returns[i])
          # 混合回报：协作 + 非协作的加权混合
          # mean_ratio=1.0：完全协作（适合合作任务）
          # mean_ratio=0.0：完全个体（适合竞争任务）
          # coop_returns[i].mean(): 所有智能体的平均回报（实现"共享回报"）
```

**折扣回报公式**：

$$R_t^{coop} = r_t + \gamma \cdot R_{t+1}^{coop} \cdot \text{mask}_t$$

$$R_t^{ncoop} = r_t + \gamma \cdot R_{t+1}^{ncoop} \cdot \text{mask}_t \cdot \text{mini\_mask}_t$$

$$R_t = \alpha \cdot \overline{R_t^{coop}} + (1-\alpha) \cdot R_t^{ncoop}$$

其中 $\alpha$ = `mean_ratio`，$\overline{\cdot}$ 表示对所有智能体取均值。

---

## 第 153-178 行：`compute_grad()` - 计算优势和损失

```python
153 |     for i in reversed(range(rewards.size(0))):
154 |         advantages[i] = returns[i] - values.data[i]
          # 优势函数：A(s_t, a_t) = R_t - V(s_t)
          # values.data：使用 .data 访问数值（不追踪梯度）
          # 含义：实际回报比价值估计高多少？
          #   A > 0：这个动作比平均水平好 → 增加概率
          #   A < 0：这个动作比平均水平差 → 降低概率

156 |     if self.args.normalize_rewards:
157 |         advantages = (advantages - advantages.mean()) / advantages.std()
          # 标准化优势：零均值、单位方差
          # 好处：减小梯度方差，稳定训练
          # 公式：A_normalized = (A - mean(A)) / std(A)
```

**Actor 损失（策略梯度）**：

```python
160 |     log_p_a = [action_out[i].view(-1, num_actions[i]) for i in range(dim_actions)]
          # 整理 log 概率：每个动作头 -> [(batch_size*n), num_actions_i]

162 |     actions = actions.contiguous().view(-1, dim_actions)
          # 动作展平: [(batch_size*n), dim_actions]

164 |     if self.args.advantages_per_action:
165 |         log_prob = multinomials_log_densities(actions, log_p_a)
              # 每个动作头分别计算 log 概率: [(batch_size*n), dim_actions]

166 |         action_loss = -advantages.view(-1).unsqueeze(-1) * log_prob
              # 每个动作头的损失 = -A * log π(a|s)
              # 每个头独立加权优势（更细粒度）

167 |         action_loss *= alive_masks.unsqueeze(-1)
              # 用 alive_mask 屏蔽已死亡智能体的损失
170 |     else:
171 |         log_prob = multinomials_log_density(actions, log_p_a)
              # 所有动作头的联合 log 概率: [(batch_size*n), 1]

172 |         action_loss = -advantages.view(-1) * log_prob.squeeze()
              # 策略梯度损失 = -A(s,a) * log π(a|s)
              # 负号：因为梯度下降，对最大化目标取负

173 |         action_loss *= alive_masks
              # 屏蔽死亡智能体

175 |     action_loss = action_loss.sum()
176 |     stat['action_loss'] = action_loss.item()   # 记录到统计字典
```

**策略梯度损失公式**：

$$\mathcal{L}_{actor} = -\sum_{t} A(s_t, a_t) \cdot \log \pi(a_t | s_t)$$

**Critic 损失（价值函数）**：

```python
179 |     targets = returns                # 目标价值 = 折扣回报

180 |     value_loss = (values - targets).pow(2).view(-1)
          # Critic 损失 = MSE(V(s_t), R_t)
          # 均方误差：价值估计与实际回报的差距

181 |     value_loss *= alive_masks         # 屏蔽死亡智能体
182 |     value_loss = value_loss.sum()
183 |     stat['value_loss'] = value_loss.item()

184 |     loss = action_loss + self.args.value_coeff * value_loss
          # 总损失：Actor 损失 + λ * Critic 损失
          # value_coeff（λ）：Critic 损失的权重（如 0.5）
          # 同时优化策略（Actor）和价值估计（Critic）
```

**Critic 损失公式**：

$$\mathcal{L}_{critic} = \sum_t \left( V(s_t) - R_t \right)^2$$

$$\mathcal{L}_{total} = \mathcal{L}_{actor} + \lambda \cdot \mathcal{L}_{critic}$$

**熵正则项**：

```python
187 |     entropy = 0
188 |     for i in range(len(log_p_a)):
189 |         entropy -= (log_p_a[i] * log_p_a[i].exp()).sum()
          # 熵：H(π) = -Σ π(a|s) * log π(a|s)
          # log_p_a[i]: log π(a|s) 已经是 log 概率
          # log_p_a[i].exp(): exp(log π) = π
          # 所以：-Σ log_p(a) * p(a) = H(π)
          # 负熵为负 → entropy > 0（减负变加）

190 |     stat['entropy'] = entropy.item()

191 |     if self.args.entr > 0:
192 |         loss -= self.args.entr * entropy
          # 如果 entr > 0，减去熵正则项（等价于最大化熵）
          # 目的：鼓励策略保持多样性，避免策略过早退化到确定性动作（过拟合）
          # 最终目标：最小化 loss = L_actor + λ * L_critic - β * H(π)

194 |     loss.backward()                  # 从总 loss 反向传播，计算所有参数的梯度
195 |     return stat
```

**完整总损失**：

$$\mathcal{L} = \mathcal{L}_{actor} + \lambda \cdot \mathcal{L}_{critic} - \beta \cdot H(\pi)$$

其中 $\beta$ = `entr`，$H(\pi)$ 是策略熵。

---

# 第三个核心方法：`run_batch()`

## 第 197-210 行：`run_batch()` - 收集训练 batch

```python
197 | def run_batch(self, epoch):
       # 运行若干个 episode，直到收集到足够的时间步数据
       # 返回：(batch, stats)

198 |     batch = []                        # 存储所有时间步的 Transition
199 |     self.stats = dict()
200 |     self.stats['num_episodes'] = 0

202 |     while len(batch) < self.args.batch_size:
          # 循环直到 batch 达到目标大小（如 500 步）

203 |         if self.args.batch_size - len(batch) <= self.args.max_steps:
204 |             self.last_step = True
              # 还差 ≤ max_steps 步就够了，标记下一局是最后一局
              # 这样只在最后一局才可能渲染（节省时间）

205 |         episode, episode_stat = self.get_episode(epoch)
              # 跑完一局，得到轨迹和统计

206 |         merge_stat(episode_stat, self.stats)  # 累加统计信息
207 |         self.stats['num_episodes'] += 1       # 计数已跑局数
208 |         batch += episode                       # 合并到大 batch

210 |     self.last_step = False                    # 重置标志
211 |     self.stats['num_steps'] = len(batch)      # 记录总步数

212 |     batch = Transition(*zip(*batch))
          # 关键操作：将 Transition 列表转置为 Transition of lists
          # 原本：[Transition(s1,a1,...), Transition(s2,a2,...), ...]
          # 变成：Transition([s1,s2,...], [a1,a2,...], ...)
          # 方便后续 torch.cat 等批量操作

213 |     return batch, self.stats
```

**`Transition(*zip(*batch))` 原理图示**：

```
原始 batch（列表方向）：
  T_0: (s_0, a_0, out_0, v_0, ...)
  T_1: (s_1, a_1, out_1, v_1, ...)
  T_2: (s_2, a_2, out_2, v_2, ...)

zip(*batch) 转置后：
  ((s_0, s_1, s_2, ...), (a_0, a_1, a_2, ...), ...)

Transition(*...) 重新打包：
  batch.state  = (s_0, s_1, s_2, ...)   ← 所有时间步的 state
  batch.action = (a_0, a_1, a_2, ...)   ← 所有时间步的 action
  ...
```

---

# 第四个核心方法：`train_batch()`

## 第 215-232 行：`train_batch()` - 完整训练步骤

```python
215 | def train_batch(self, epoch):
       # 一次完整的训练步骤：收集数据 → 计算梯度 → 更新参数
       # 返回：stat（损失和统计信息）

216 |     batch, stat = self.run_batch(epoch)    # 收集 batch
217 |     self.optimizer.zero_grad()             # 清零所有参数的梯度（必须！）
                                                  # 否则梯度会累积叠加

219 |     s = self.compute_grad(batch)           # 计算损失并反向传播
220 |     merge_stat(s, stat)                    # 合并损失统计

222 | #   for name, param in self.policy_net.named_parameters():
223 | #       print(name)
224 | #       print(param.grad)
          # 注释掉的调试代码：打印每个参数的梯度（调试梯度消失/爆炸时用）

226 |     for p in self.params:
227 |         if p._grad is not None:
228 |             p._grad.data /= stat['num_steps']
          # 手动梯度归一化：将梯度除以总步数
          # 等效于"对所有时间步取平均损失"而非"求和损失"
          # 防止 batch 越大梯度越大导致学习率隐式变化
          # 注意：compute_grad 中用的是 loss.sum()，所以这里手动除以步数

229 |     self.optimizer.step()                  # 用平均梯度更新参数

231 |     return stat
```

**完整训练循环流程图**：

```
train_batch(epoch)
│
├── run_batch(epoch)
│   ├── while len(batch) < batch_size:
│   │   └── get_episode(epoch)
│   │       ├── env.reset()
│   │       ├── for t in max_steps:
│   │       │   ├── policy_net(x, info) → action_out, value, prev_hid
│   │       │   ├── select_action() → action
│   │       │   ├── env.step(action) → next_state, reward, done
│   │       │   └── Transition(state, action, ...)
│   │       └── return episode, stat
│   └── return batch, stat
│
├── optimizer.zero_grad()
├── compute_grad(batch)
│   ├── 计算折扣回报 R_t（倒序）
│   ├── 计算优势 A_t = R_t - V(s_t)
│   ├── Action Loss = -A_t * log π(a_t|s_t)
│   ├── Value Loss  = (V(s_t) - R_t)²
│   ├── Entropy     = -Σ π log π
│   ├── Total Loss  = L_act + λ * L_val - β * H
│   └── loss.backward()
│
├── grad /= num_steps（手动归一化）
└── optimizer.step()（参数更新）
```

---

# 辅助方法

## 第 233-243 行：`state_dict()` 和 `load_state_dict()`

```python
233 | def state_dict(self):
234 |     return self.optimizer.state_dict()
       # 返回优化器的状态（学习率、动量等）
       # 用于模型检查点（checkpoint）的保存
       # 注意：只保存优化器状态，不保存网络参数
       # 网络参数由 policy_net.state_dict() 单独保存

236 | def load_state_dict(self, state):
237 |     self.optimizer.load_state_dict(state)
       # 从保存的状态恢复优化器（用于断点续训）
       # 恢复后优化器的动量等内部状态与保存时一致
```

---

## 总结：Trainer 核心设计思想

| 方法 | 职责 | 输入 | 输出 |
|------|------|------|------|
| `get_episode()` | 运行一局，收集轨迹 | `epoch` | `(episode, stat)` |
| `compute_grad()` | 计算 Actor-Critic 总损失并反向传播 | `batch` | `stat（损失值）` |
| `run_batch()` | 聚合多局数据为训练 batch | `epoch` | `(batch, stat)` |
| `train_batch()` | 完整训练步骤（数据收集+参数更新） | `epoch` | `stat` |

**训练范式**：

本文件实现的是 **A2C（Advantage Actor-Critic）** 的离线变体，特点：
- **Actor**（策略）：最大化 $A(s,a) \cdot \log\pi(a|s)$（策略梯度）
- **Critic**（价值）：最小化 $(V(s) - R)^2$（回归到折扣回报）
- **熵正则**：最大化策略熵，鼓励探索
- **共享奖励**：`mean_ratio` 控制团队合作程度（HyperComm 中默认完全合作）
- **梯度截断（TBPTT）**：每隔 `detach_gap` 步截断 LSTM 梯度，平衡长期依赖与计算效率
