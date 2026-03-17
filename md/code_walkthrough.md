# HyperComm 代码全流程梳理

本文档按照程序实际执行顺序，从入口到核心模块，逐层展开，每一步都给出对应的文件与函数。

---

## 目录

1. [程序入口：`main.py`](#1-程序入口mainpy)
2. [环境初始化：`data.py` → `env_wrappers.py`](#2-环境初始化datapy--env_wrapperspy)
3. [策略网络构建：`HyperComm.py` `__init__`](#3-策略网络构建hypercommpy-__init__)
4. [训练主循环：`trainer.py` `train_batch`](#4-训练主循环trainerpy-train_batch)
   - 4.1 收集数据：`run_batch` → `get_episode`
   - 4.2 动作采样：`action_utils.py`
   - 4.3 策略网络前向传播：`HyperComm.forward`
   - 4.4 超图编码：`gnn_layers.py` `HyperGraph`
   - 4.5 拓扑生成：`topo_generator`（Gumbel-Softmax）
   - 4.6 消息分发：`gnn_layers.py` `GAT`
   - 4.7 梯度计算：`compute_grad`
   - 4.8 参数更新
5. [模型保存与加载](#5-模型保存与加载)
6. [数据结构速查表](#6-数据结构速查表)
7. [超参数速查表](#7-超参数速查表)

---

## 1. 程序入口：`main.py`

**文件**：`main.py`（非 SMAC 环境入口）  
**文件**：`main_smac.py`（SMAC / 星际争霸 II 专用入口，逻辑相同）

### 执行顺序

```
python main.py --env_name traffic_junction --nagents 5 ...
         │
         ▼
if __name__ == '__main__':
    1. 全局配置（DoubleTensor / spawn / gym 日志）
    2. argparse 解析所有超参数 → args
    3. data.init()  初始化环境
    4. 从环境读取 obs_size / num_actions / dim_actions → 补充到 args
    5. parse_action_args(args)  设置 naction_heads
    6. HyperComm(args)  构建策略网络
    7. 共享内存 share_memory_()（多进程用）
    8. Trainer / MultiProcessTrainer
    9. 定义日志字典 log
    10. 定义 run / save / load / signal_handler 函数
    11. （可选）load 检查点
    12. run(args.num_epochs)  启动训练
```

### 关键初始化代码（`main.py` `__main__` 块）

```python
env = data.init(args.env_name, args, False)      # ① 创建环境

args.obs_size   = env.observation_dim            # ② 从环境读取维度
args.num_actions = env.num_actions
args.nagents    = env.nagents

parse_action_args(args)                          # ③ 设置 naction_heads

policy_net = HyperComm(args)                     # ④ 构建网络

for p in policy_net.parameters():               # ⑤ 共享内存（多进程）
    p.data.share_memory_()

trainer = Trainer(args, policy_net, env)         # ⑥ 构建训练器
```

### `run()` 外层循环结构

```
num_epochs 个 epoch
  └── epoch_size 次 train_batch      ← 每次调用更新一次参数
        └── 每次 train_batch:
              run_batch()            ← 收集 batch_size 步数据
              compute_grad()         ← 计算损失 + 反向传播
              optimizer.step()       ← 更新参数
```

---

## 2. 环境初始化：`data.py` → `env_wrappers.py`

**文件**：`data.py`  
**文件**：`env_wrappers.py`

### `data.init()`

```python
# data.py
def init(env_name, args, final_init=True):
    if env_name == 'predator_prey':
        env = gym.make('PredatorPrey-v0')
        env.multi_agent_init(args)
        env = GymWrapper(env, args)          # 统一封装
    elif env_name == 'traffic_junction':
        env = gym.make('TrafficJunction-v0')
        env.multi_agent_init(args)
        env = GymWrapper(env, args)          # 统一封装
    elif env_name == 'smac':
        env = SMACWrapper(args)              # 星际争霸专用封装
    return env
```

### `GymWrapper` 的作用（`env_wrappers.py`）

| 方法 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `reset()` | — | `Tensor [1, n, obs_size]` | 重置环境，返回统一格式观测 |
| `step(actions)` | `list[int]` | `(state, reward, done, info)` | 执行动作，返回下一状态 |
| `observation_dim` | — | `int` | 单智能体观测维度 |
| `num_actions` | — | `int` | 每个动作头的离散动作数 |
| `dim_actions` | — | `int` | 动作头数量 |
| `get_avail_actions()` | — | `ndarray [n, num_actions]` | SMAC 可用动作掩码 |

> **关键点**：所有后续代码看到的 `state` 形状都是 `[1, n, obs_size]`，这是 `GymWrapper` 统一格式化的结果。

---

## 3. 策略网络构建：`HyperComm.py` `__init__`

**文件**：`HyperComm.py`  
**类**：`HyperComm(nn.Module)`

### 网络层一览

```
HyperComm.__init__
├── obs_encoder         Linear(obs_size → hid_size)        观测编码
├── lstm_cell           LSTMCell(hid_size, hid_size)        时序记忆
├── Hypergraph_Encoder  HyperGraph(args)                    超图编码器（创新点一）
├── gumbel_softmax_mlp  Sequential(MLP → 2)                 拓扑生成器（创新点二）
│     仅当 first_graph_complete=False 时创建
├── comm_encoder        GAT(...)                            可选 GAT 预编码器
│     仅当 use_gat_encoder=True 时创建
├── distributer         GAT(hid→gat_hid, num_heads)         消息分发（创新点三）
├── message_encoder     Linear(hid→hid)                     可选消息压缩
├── message_decoder     Linear(hid→hid)                     可选消息解压
├── action_heads        ModuleList[ Linear(2*hid → n_act) ] 动作输出头
└── value_head          Linear(2*hid → 1)                   价值输出头
```

### 初始化时的特殊处理

```python
# comm_init='zeros'：让训练初期通信模块输出为零（等效于无通信启动）
if args.comm_init == 'zeros':
    self.gumbel_softmax_mlp.apply(self.init_linear)  # 递归把所有 Linear 权重置零
```

---

## 4. 训练主循环：`trainer.py` `train_batch`

**文件**：`trainer.py`  
**类**：`Trainer`

### 4.1 收集数据：`run_batch` → `get_episode`

```
train_batch(epoch)
  └── run_batch(epoch)                          ← 循环收集直到够 batch_size 步
        └── get_episode(epoch)                  ← 跑一整局游戏
              ├── env.reset() → state
              ├── policy_net.init_hidden()       ← LSTM 全零初始化
              └── for t in range(max_steps):
                    policy_net(x, info)          ← 前向传播（见 4.3）
                    select_action()              ← 采样动作（见 4.2）
                    translate_action()           ← 转换格式
                    env.step(actual)             ← 执行动作
                    存储 Transition(...)
                    if done: break
```

### Transition 数据结构

```python
Transition = namedtuple('Transition', (
    'state',            # [1, n, obs_size]  当前观测
    'action',           # [n, dim_actions]  采样到的动作索引
    'action_out',       # list[Tensor]      各动作头的 log_probs
    'value',            # [n, 1]            Critic 估计的 V(s)
    'episode_mask',     # [n]               0=回合刚结束，截断折扣传播
    'episode_mini_mask',# [n]               0=该智能体已完成子任务
    'next_state',       # [1, n, obs_size]  下一时刻观测
    'reward',           # [n]               各智能体即时奖励
    'misc',             # dict              alive_mask 等附加信息
))
```

`run_batch` 结束时执行关键转置：

```python
batch = Transition(*zip(*batch))
# 将 list of Transitions → Transition of lists
# 例：batch.reward 变成 shape [T, n] 的张量，T = 总步数
```

---

### 4.2 动作采样：`action_utils.py`

**文件**：`action_utils.py`

```python
# select_action：从策略网络的 log_probs 中采样动作
action = select_action(args, action_out, available_actions)
# 离散动作：log_prob → exp → 多项式采样
# 有可用动作掩码时：将非法动作的 log_prob 置 -inf 再 softmax

# translate_action：将动作张量转换为环境接受的格式
action, actual = translate_action(args, env, action)
# action：保留网络输出的索引（用于 log_prob 计算）
# actual：转为 numpy，传给 env.step()
```

---

### 4.3 策略网络前向传播：`HyperComm.forward`

**文件**：`HyperComm.py`  
**方法**：`forward(x, info={})`

```
输入：x = [state, (hidden_state, cell_state)]
        state: [1, n, obs_size]
        hidden_state / cell_state: [n, hid_size]

① obs_encoder(obs)              → encoded_obs [1, n, hid]
② get_agent_mask(...)           → agent_mask  [n, 1]   (0=死亡)
③ lstm_cell(encoded_obs, prev)  → hidden_state, cell_state [n, hid]

④ Hypergraph_Encoder(obs)       → comm [n, hid], H_matrix [n, n]  ◀ 创新点一
⑤ comm *= agent_mask            (屏蔽死亡智能体发出的消息)

⑥ topo_generator(mlp, comm, agent_mask)  → adj [n, n]             ◀ 创新点二
   （或 get_complete_graph 若 first_graph_complete=True）

⑦ distributer(comm, adj)        → comm [n, gat_hid*num_heads]     ◀ 创新点三
   F.elu(...)

⑧ comm *= agent_mask            (屏蔽死亡智能体接收到的消息)

⑨ cat(hidden_state, comm) → [n, 2*hid]
   action_heads → [F.log_softmax → log π(a|s)]  形状 [1, n, num_actions]
   value_head   → V(s)                           形状 [n, 1]

输出：action_out, value_head, (hidden_state, cell_state)
```

---

### 4.4 超图编码：`gnn_layers.py` `HyperGraph`

**文件**：`gnn_layers.py`  
**类**：`HyperGraph`  
**入口**：`forward(hidden_state)` → 内部调用 `edgefeat_generate`

```
edgefeat_generate(obs):
  ① Q = wq(obs), K = wk(obs)              [batch, n, qk_hid]
  ② sim = Q @ K^T / sqrt(d)              [batch, n, n]  相似度矩阵
  ③ Hypergraph_generator(sim):
       TopK(sim, k=n//4)  →  H           [batch, n, n]  关联矩阵
       H[i][e]=1 表示智能体 i 属于超边 e

  ④ node_feat = encoder(obs)             [batch, n, hid]

  ⑤ node2edge(node_feat, H):
       MLP(node_feat)                               变换节点特征
       edge_init = H @ node_feat                    粗聚合
       attention = MLP([node, edge_init])            计算注意力
       H_weight = softmax(attention * H) * H         两次乘 H（防 softmax 泄漏）
       edges = H_weight @ node_feat                 [batch, n, hid]

  ⑥ edge2node(edges, node_feat, H):
       cat(H^T @ edges, node_feat) → MLP           [batch, n, hid]

输出：comm [1, n, hid],  H_matrix [1, n, n]
```

**为什么 `node2edge` 要乘两次 H**：

```
问题：softmax(x * H) 中，H=0 的位置 x=0，但 e^0=1 ≠ 0
      softmax 后非成员节点权重仍非零
解决：softmax 后再乘一次 H，强制将非成员权重置零
```

---

### 4.5 拓扑生成：`topo_generator`（Gumbel-Softmax）

**文件**：`HyperComm.py`  
**方法**：`topo_generator(gumbel_softmax_mlp, hidden_state, agent_mask, directed)`

```
① 构造所有有序对特征 [n, n, 2*hid]：
   hard_attn_input[i][j] = cat(e_i, e_j)

② Gumbel-Softmax（hard=True）：
   logits = gumbel_softmax_mlp(hard_attn_input)  [n, n, 2]
   output = gumbel_softmax(logits, hard=True)
     前向：argmax → one-hot（离散、稀疏）
     反向：softmax 的连续梯度（直通估计 STE）

③ 无向图时平均 logit 保证对称性：
   logit = 0.5 * MLP(e_i, e_j) + 0.5 * MLP(e_j, e_i)

④ 取"连通"通道（index=1）→ adj [n, n]

⑤ adj *= agent_mask * agent_mask^T   (双向屏蔽死亡智能体)

输出：adj [n, n]，元素为 0（断开）或 1（连通，STE 可微）
```

---

### 4.6 消息分发：`gnn_layers.py` `GAT`

**文件**：`gnn_layers.py`  
**类**：`GAT`  
**方法**：`forward(input, adj)`

```
输入：input [n, hid],  adj [n, n]（由 topo_generator 生成）

① h = input @ W                           [n, num_heads, out_features]

② 计算注意力分数（对所有有序对）：
   coeff_i = h_i @ a_i                    [n, 1]
   coeff_j = h_j @ a_j                    [n, 1]
   e[i,j]  = LeakyReLU(coeff_i[i] + coeff_j[j])  [n, n, num_heads]

   （等价于原始 GAT：e_ij = LeakyReLU(a^T · [Wh_i ‖ Wh_j])，但避免拼接）

③ attention = e * adj                    第一次乘：清零非邻居分数
   attention = softmax(attention, dim=1)  归一化（此处有数学陷阱）
   attention = attention * adj           第二次乘：强制清零 + 保留梯度

   （若 normalize=True：再归一化到精确和为 1）

④ h'_i = Σ_j α_ij · h_j                 邻居特征加权聚合

⑤ average=False：多头拼接 → [n, num_heads * out_features]
   average=True：多头平均 → [n, out_features]

输出：聚合后的节点特征（即更新后的通信向量 comm'）
```

**为什么 GAT 要乘两次 adj**：

```
陷阱：softmax(0) = e^0 / Σe^? ≠ 0
      第一次清零后，softmax 仍给非邻居分配权重

修补：第二次乘 adj 强制清零
额外收益：adj 的梯度路径被保留
         → 梯度可以反向流入 topo_generator
         → Gumbel-Softmax MLP 可以从消息聚合效果中学习
```

---

### 4.7 梯度计算：`compute_grad`

**文件**：`trainer.py`  
**方法**：`compute_grad(batch)`

```
输入：batch（Transition of lists，来自 run_batch）

① 提取数据：
   rewards         [T, n]
   episode_masks   [T, n]   0 = 回合结束，截断折扣
   episode_mini_masks [T, n] 0 = 子任务完成
   actions         [T, n, dim_actions]
   values          [T, n]   Critic 估计
   alive_masks     [T*n]    0 = 已死亡

② 倒序计算 Monte-Carlo 回报（从 T-1 到 0）：
   coop_returns[t]  = r[t] + γ * coop_returns[t+1] * episode_mask[t]
   ncoop_returns[t] = r[t] + γ * ncoop_returns[t+1] * episode_mask[t] * episode_mini_mask[t]
   returns[t] = ρ * mean(coop_returns[t]) + (1-ρ) * ncoop_returns[t]
   （ρ = mean_ratio，协作程度）

③ 优势函数：
   advantages[t] = returns[t] - values[t]   A(s,a) = R_t - V(s_t)

④ 策略梯度损失（Actor）：
   log_prob    = Σ_k log π(a_k | s)         各动作头联合 log 概率
   action_loss = -A(s,a) * log π(a|s)
   action_loss *= alive_masks               屏蔽死亡智能体

⑤ 价值损失（Critic）：
   value_loss = MSE(V(s), R_t)
   value_loss *= alive_masks

⑥ 熵正则化：
   entropy = -Σ π(a|s) * log π(a|s)

⑦ 总损失：
   L = action_loss + λ * value_loss - β * entropy
   L.backward()   ← 计算梯度
```

---

### 4.8 参数更新

**文件**：`trainer.py`  
**方法**：`train_batch`

```python
# 手动梯度归一化（等价于 loss.mean()，消除不同局数长度的影响）
for p in self.params:
    if p._grad is not None:
        p._grad.data /= stat['num_steps']

# RMSprop 更新
self.optimizer.step()

# 学习率衰减（每个 epoch 后 lr × 0.99）
# 注意：scheduler.step() 在 main.py 的 run() 中调用
```

---

## 5. 模型保存与加载

**文件**：`main.py`

```python
def save(final, epoch=0):
    d = {
        'policy_net': policy_net.state_dict(),  # 网络权重
        'log':        log,                       # 训练曲线数据
        'trainer':    trainer.state_dict()       # 优化器状态（含 lr、动量）
    }
    if final:
        torch.save(d, run_dir / 'model.pt')         # 覆盖保存，每 epoch 刷新
    else:
        torch.save(d, run_dir / f'model_ep{epoch}.pt')  # 中途检查点

def load(path):
    d = torch.load(path)
    policy_net.load_state_dict(d['policy_net'])
    log.update(d['log'])
    trainer.load_state_dict(d['trainer'])
```

保存路径自动递增编号：`saved/traffic_junction/run1/model.pt`、`run2/`、...

---

## 6. 数据结构速查表

| 张量 | 形状 | 含义 |
|---|---|---|
| `state` | `[1, n, obs_size]` | 当前时刻所有智能体观测（GymWrapper 统一格式） |
| `hidden_state` | `[n, hid_size]` | LSTM 隐状态 |
| `cell_state` | `[n, hid_size]` | LSTM 单元状态 |
| `comm`（超图后） | `[n, hid_size]` | 超图编码后的通信特征 |
| `H_matrix` | `[n, n]` | 超图关联矩阵，H[i][e]=1 表示 i 属于超边 e |
| `adj` | `[n, n]` | 通信拓扑图邻接矩阵（Gumbel-Softmax 生成） |
| `comm`（GAT 后） | `[n, gat_hid*heads]` | GAT 消息聚合后的特征 |
| `action_out` | `list[ [1,n,num_act] ]` | 各动作头的 log 概率分布 |
| `value_head` | `[n, 1]` | 各智能体的状态价值估计 V(s) |
| `rewards` | `[T, n]` | 一个 batch 所有步骤的奖励 |
| `returns` | `[T, n]` | Monte-Carlo 折扣累计回报 |
| `advantages` | `[T, n]` | 优势估计 A(s,a)=R_t-V(s_t) |
| `alive_masks` | `[T*n]` | 存活掩码，死亡智能体损失清零 |

---

## 7. 超参数速查表

| 参数 | 默认值 | 作用 |
|---|---|---|
| `hid_size` | 64 | LSTM / 大多数层的宽度 |
| `qk_hid_size` | 128 | 超图 Q/K 投影维度 |
| `gat_hid_size` | 64 | GAT 每头输出维度 |
| `gat_num_heads` | 1 | distributer GAT 头数 |
| `mean_ratio` | 0 | 协作回报混合比 ρ（0=完全个体，1=完全合作） |
| `gamma` | 1.0 | 折扣因子（1.0 = 无折扣 MC 回报） |
| `lrate` | 0.001 | RMSprop 初始学习率 |
| `value_coeff` | 0.01 | Critic 损失权重 λ |
| `entr` | 0 | 熵正则系数 β |
| `detach_gap` | 10000 | TBPTT 梯度截断间隔（默认不截断） |
| `comm_init` | 'uniform' | 通信模块初始化（'zeros'=零初始化） |
| `batch_size` | 500 | 每次参数更新的时间步数 |
| `epoch_size` | 10 | 每 epoch 内的 train_batch 次数 |
| `first_graph_complete` | False | True=跳过拓扑学习，用全连接图 |
| `comm_mask_zero` | False | True=屏蔽所有通信（消融实验基线） |

---

## 阅读路径建议

按以下顺序阅读，每次专注一个功能边界：

```
第一轮（理解数据流）
  main.py  __main__块  →  data.py init()  →  env_wrappers.py GymWrapper

第二轮（理解网络结构）
  HyperComm.py  __init__  →  gnn_layers.py  HyperGraph.__init__  →  GAT.__init__

第三轮（理解前向传播）
  HyperComm.py  forward()  →  gnn_layers.py  HyperGraph.forward()  →  GAT.forward()

第四轮（理解训练）
  trainer.py  train_batch  →  run_batch  →  get_episode  →  compute_grad

第五轮（理解动作接口）
  action_utils.py  parse_action_args  →  select_action  →  translate_action
```
