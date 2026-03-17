# HyperComm: Hypergraph-based Communication in Multi-Agent Reinforcement Learning

本项目是论文 **"HyperComm: Hypergraph-based Communication in Multi-Agent Reinforcement Learning"** 的官方代码实现。HyperComm 提出了一种基于超图（Hypergraph）的多智能体通信机制，利用超图结构对智能体之间的高阶关系进行建模，从而实现更有效的多智能体协作。

---

## 目录

- [项目概述](#项目概述)
- [项目架构](#项目架构)
- [文件详细说明](#文件详细说明)
  - [核心模型文件](#核心模型文件)
  - [训练相关文件](#训练相关文件)
  - [环境相关文件](#环境相关文件)
  - [工具函数文件](#工具函数文件)
  - [运行脚本](#运行脚本)
  - [环境定义（envs/）](#环境定义envs)
  - [其他目录](#其他目录)
- [文件依赖关系图](#文件依赖关系图)
- [环境依赖](#环境依赖)
- [安装说明](#安装说明)
- [训练运行](#训练运行)

---

## 项目概述

HyperComm 在多智能体强化学习（MARL）框架中引入了超图通信机制。核心思想是：

1. **超图生成**：根据智能体的观测（observations），通过注意力机制计算智能体间的相似性矩阵，并基于 Top-K 选择生成超图关联矩阵（Hypergraph Incidence Matrix）。
2. **消息传递**：在超图结构上进行节点→超边→节点的两阶段消息聚合，从而捕获智能体间的高阶通信关系。
3. **通信图学习**：通过 Gumbel-Softmax 机制学习稀疏的通信拓扑图（Communication Topology），以决定哪些智能体之间传递消息。
4. **策略决策**：将通信后的特征与隐藏状态拼接后，经过动作头和价值头输出策略分布和状态价值估计。

训练算法采用基于策略梯度的 **Actor-Critic** 方法（REINFORCE with baseline）。

---

## 项目架构

```
HyperComm/
├── main.py                  # 主入口（Predator-Prey / Traffic Junction）
├── main_smac.py             # 主入口（StarCraft Multi-Agent Challenge）
├── HyperComm.py             # 核心模型：HyperComm 网络
├── gnn_layers.py            # 图神经网络层：GAT + HyperGraphConv + HyperGraph
├── trainer.py               # 训练器（通用环境）
├── trainer_smac.py          # 训练器（SMAC 环境专用）
├── multi_processing.py      # 多进程并行训练
├── data.py                  # 环境初始化工厂
├── env_wrappers.py          # 环境接口封装（GymWrapper / SMACWrapper）
├── action_utils.py          # 动作处理工具函数
├── utils.py                 # 通用工具函数
├── install_sc2.sh           # StarCraft II 安装脚本
├── run_pp_medium.sh         # Predator-Prey medium 场景运行脚本
├── run_pp_hard.sh           # Predator-Prey hard 场景运行脚本
├── run_tj_easy.sh           # Traffic Junction easy 场景运行脚本
├── run_tj_medium.sh         # Traffic Junction medium 场景运行脚本
├── run_tj_hard.sh           # Traffic Junction hard 场景运行脚本
├── run_smac.sh              # SMAC 场景运行脚本
├── envs/                    # 环境定义
│   └── ic3net-envs/         # IC3Net 环境包（Predator-Prey, Traffic Junction）
├── 3rdparty/                # 第三方依赖（StarCraft II 引擎）
└── saved/                   # 模型保存目录
```

---

## 文件详细说明

### 核心模型文件

#### `HyperComm.py` — 核心通信模型

这是整个项目最核心的文件，定义了 **HyperComm** 网络模型（`nn.Module`）。

**主要组件：**
| 组件 | 类型 | 说明 |
|------|------|------|
| `obs_encoder` | `nn.Linear` | 将原始观测编码为隐藏表示 |
| `lstm_cell` | `nn.LSTMCell` | 维护每个智能体的时序隐藏状态 |
| `Hypergraph_Encoder` | `HyperGraph`（来自 `gnn_layers.py`） | 基于观测生成超图并通过超图卷积聚合节点特征 |
| `gumbel_softmax_mlp` | `nn.Sequential` | 通信拓扑生成器（Gumbel-Softmax hard attention） |
| `distributer` | `GAT`（来自 `gnn_layers.py`） | 基于 GAT 的消息分发和聚合模块 |
| `comm_encoder` | `GAT`（可选） | 在学习通信图之前对状态进行预编码 |
| `message_encoder / decoder` | `nn.Linear`（可选） | 消息编解码器 |
| `action_heads` | `nn.ModuleList` | 动作输出头（策略网络） |
| `value_head` | `nn.Linear` | 值函数输出头（Critic） |

**前向传播流程：**
1. 观测编码 → LSTM 更新隐藏状态
2. 超图编码器生成超图关联矩阵并聚合特征
3. 通过 Gumbel-Softmax MLP 生成通信拓扑图
4. GAT 在通信图上传播消息
5. 拼接隐藏状态与通信消息 → 输出动作分布和价值估计

**关键方法：**
- `forward()`: 完整的前向传播
- `topo_generator()`: 基于 Gumbel-Softmax 的通信拓扑生成
- `get_agent_mask()`: 生成智能体掩码（处理不活跃的智能体）
- `get_complete_graph()`: 生成全连接图
- `init_hidden()`: 初始化 LSTM 隐藏/细胞状态

---

#### `gnn_layers.py` — 图神经网络层定义

包含三个核心网络模块：

**1. `GAT` (Graph Attention Network)**
- 标准的图注意力网络层
- 支持多头注意力（multi-head attention）
- 支持自环控制（`self_loop_type`: 0=无自环, 1=有自环, 2=由注意力机制决定）
- 支持系数归一化（`normalize`）
- 用于 HyperComm 中的消息分发器（distributer）和图编码器（comm_encoder）

**2. `HyperGraphConv` (Hypergraph Convolution)**
- 基于超图的卷积操作
- 实现了 $\mathbf{X}' = \mathbf{D}^{-1/2} \mathbf{H} \mathbf{W} \mathbf{B}^{-1} \mathbf{H}^T \mathbf{D}^{-1/2} \mathbf{X}$ 的超图卷积公式
- 其中 $\mathbf{H}$ 为超图关联矩阵、$\mathbf{W}$ 为可学习的超边权重、$\mathbf{D}$ 和 $\mathbf{B}$ 分别为节点度和超边度的对角矩阵

**3. `HyperGraph` (Hypergraph Encoder)**
- 完整的超图编码模块，被 `HyperComm` 调用
- **超图生成**：通过 Query 向量的自注意力计算相似矩阵，Top-K 选择生成关联矩阵 $\mathbf{H}$
- **节点→超边聚合** (`node2edge`)：使用注意力加权将节点特征聚合到超边
- **超边→节点聚合** (`edge2node`)：将超边特征传回节点并与原始节点特征拼接
- **输入**：智能体观测 → **输出**：聚合后的智能体特征 + 超图关联矩阵 $\mathbf{H}$

---

### 训练相关文件

#### `trainer.py` — 通用训练器

用于 Predator-Prey 和 Traffic Junction 环境的训练器类 `Trainer`。

**核心方法：**
| 方法 | 说明 |
|------|------|
| `get_episode(epoch)` | 运行一个完整 episode，收集 (state, action, reward, ...) 轨迹 |
| `run_batch(epoch)` | 收集满足 `batch_size` 的 transitions |
| `compute_grad(batch)` | 计算 Actor-Critic 的策略梯度、价值损失和熵正则项 |
| `train_batch(epoch)` | 执行一次完整的"采样→计算梯度→参数更新"流程 |

**训练算法细节：**
- 使用 **RMSprop** 优化器
- 回报计算支持协作/非协作混合（`mean_ratio` 控制合作程度）
- 支持 advantage 归一化（`normalize_rewards`）
- 使用 `alive_mask` 处理部分观测/部分活跃智能体
- 支持基于 `detach_gap` 的隐藏状态截断（防止 BPTT 过长）

---

#### `trainer_smac.py` — SMAC 专用训练器

继承同样的设计理念，但针对 SMAC 环境做了适配：

**与 `trainer.py` 的关键区别：**
- Episode 结束条件由环境的 `terminated` 信号控制，而非固定最大步数
- 支持 SMAC 的 **可用动作掩码**（`get_avail_actions()`），将不可用动作的 log 概率设为 $-\infty$
- 使用 `StepLR` 学习率调度器（`gamma=0.997`）
- 奖励是标量而非向量（SMAC 使用全局共享奖励）

---

#### `multi_processing.py` — 多进程并行训练

实现了 `MultiProcessTrainer` 和 `MultiProcessWorker`，用于并行采样以加速训练。

**工作原理：**
1. 主进程 + N-1 个工作进程同时进行环境交互和梯度计算
2. 使用 `torch.multiprocessing.Pipe` 进行进程间通信
3. 工作进程独立运行 `run_batch` 和 `compute_grad`
4. 主进程汇总所有梯度后执行一次参数更新
5. 模型参数通过 `share_memory_()` 在进程间共享

---

### 环境相关文件

#### `data.py` — 环境初始化工厂

根据 `env_name` 参数创建并返回对应的环境实例：

| env_name | 环境 | 封装方式 |
|----------|------|----------|
| `predator_prey` | `PredatorPrey-v0` | `GymWrapper` |
| `traffic_junction` | `TrafficJunction-v0` | `GymWrapper` |
| `smac` | StarCraft II | `SMACWrapper` |

---

#### `env_wrappers.py` — 环境接口封装

提供统一的环境接口，使不同环境能被训练器统一调用。

**`GymWrapper`**（用于 Predator-Prey 和 Traffic Junction）：
- 将 OpenAI Gym 环境封装为统一接口
- 提供 `observation_dim`、`num_actions`、`dim_actions` 等属性
- 处理观测的展平（flatten）和张量化
- 自动将数据转移到指定设备（CPU/GPU）

**`SMACWrapper`**（用于 StarCraft II）：
- 封装 `pymarl` 的 `StarCraft2Env`
- 从 `env_info` 获取环境参数
- 提供 `get_avail_actions()` 方法处理可用动作掩码
- 处理 SMAC 特有的 step 接口（奖励为标量、done 为布尔值）

---

### 工具函数文件

#### `action_utils.py` — 动作处理工具

| 函数 | 说明 |
|------|------|
| `parse_action_args(args)` | 解析动作空间参数，支持离散/连续/多头动作 |
| `select_action(args, action_out, available_actions)` | 从策略输出中采样动作。对 SMAC 环境支持可用动作掩码 |
| `translate_action(args, env, action)` | 将模型输出的动作转换为环境可接受的格式 |

---

#### `utils.py` — 通用工具函数

| 函数/类 | 说明 |
|---------|------|
| `LogField` | 日志字段的命名元组，用于记录训练过程中的指标 |
| `merge_stat(src, dest)` | 合并统计信息字典（累加数值型、扩展列表型） |
| `multinomials_log_density()` | 计算多项分布的联合 log 概率密度 |
| `normal_entropy()` / `normal_log_density()` | 高斯分布的熵和 log 概率密度（用于连续动作空间） |
| `get_flat_params_from()` / `set_flat_params_to()` | 将模型参数展平/恢复 |
| `init_args_for_env(parser)` | 根据环境名注入环境特有的命令行参数 |
| `display_models()` | 打印模型结构 |
| `Timer` | 计时器上下文管理器 |
| `pca()` | PCA 降维工具 |

---

### 运行脚本

| 脚本 | 环境 | 场景 | 智能体数 | 网格大小 |
|------|------|------|----------|----------|
| `run_pp_medium.sh` | Predator-Prey | Medium | 10 | 20×20 |
| `run_pp_hard.sh` | Predator-Prey | Hard | 25 | 20×20 |
| `run_tj_easy.sh` | Traffic Junction | Easy | 5 | 6×6 |
| `run_tj_medium.sh` | Traffic Junction | Medium | 10 | 14×14 |
| `run_tj_hard.sh` | Traffic Junction | Hard | 20 | 18×18 |
| `run_smac.sh` | StarCraft II | 10m_vs_11m | 10 | — |
| `install_sc2.sh` | — | — | — | 安装 StarCraft II 引擎和 SMAC 地图 |

---

### 环境定义（envs/）

#### `envs/ic3net-envs/`

来自 [IC3Net](https://github.com/apsdehal/ic3net-envs) 的多智能体环境包：

- **`predator_prey_env.py`**：捕食者-猎物环境。多个捕食者在网格世界中协作捕捉猎物。每个智能体只能观测自身周围有限视野内的信息。
- **`traffic_junction_env.py`**：交通路口环境。多辆车在交叉路口中行驶，需要协调避免碰撞。不同难度对应不同拓扑（easy=单路口, medium=双路口, hard=四路口）。
- **`traffic_helper.py`**：交通环境的辅助工具函数。

---

### 其他目录

| 目录 | 说明 |
|------|------|
| `3rdparty/StarCraftII/` | StarCraft II 游戏引擎（用于 SMAC 环境） |
| `3rdparty/StarCraftII/Maps/SMAC_Maps/` | SMAC 实验用地图文件（如 `8m.SC2Map`, `10m_vs_11m.SC2Map` 等） |
| `saved/` | 训练保存的模型检查点（按环境名和运行编号组织） |
| `__pycache__/` | Python 字节码缓存 |

---

## 文件依赖关系图

```
main.py / main_smac.py          ← 程序入口
    ├── data.py                  ← 环境初始化
    │   ├── env_wrappers.py      ← 环境封装层
    │   │   ├── GymWrapper       ← PP / TJ 环境
    │   │   └── SMACWrapper      ← SMAC 环境
    │   └── ic3net_envs/         ← 底层环境实现
    ├── HyperComm.py             ← 核心模型
    │   └── gnn_layers.py        ← GNN 网络层
    │       ├── GAT              ← 图注意力层
    │       ├── HyperGraphConv   ← 超图卷积层
    │       └── HyperGraph       ← 超图编码器
    ├── trainer.py               ← 训练循环（PP / TJ）
    │   ├── action_utils.py      ← 动作采样与转换
    │   └── utils.py             ← 通用工具
    ├── trainer_smac.py          ← 训练循环（SMAC）
    │   ├── action_utils.py
    │   └── utils.py
    └── multi_processing.py      ← 多进程训练
        └── trainer.py / trainer_smac.py
```

---

## 环境依赖

- Python 3.6+
- PyTorch（推荐 GPU 版本）
- OpenAI Gym
- NumPy
- [SMAC](https://github.com/oxwhirl/smac)（StarCraft Multi-Agent Challenge）
- [ic3net-envs](https://github.com/apsdehal/ic3net-envs)（Predator-Prey & Traffic Junction）
- Visdom（可选，用于训练过程可视化）

---

## 安装说明

### 1. 安装 StarCraft II 和 SMAC

```bash
bash install_sc2.sh
```

该脚本会下载 SC2.4.6.2.69232 到 `3rdparty` 目录并复制所需地图。安装后需设置环境变量：

```bash
export SC2PATH=[你的 SC2 路径，如 /path/to/3rdparty/StarCraftII]
```

### 2. 安装 Predator-Prey 和 Traffic Junction 环境

```bash
cd envs/ic3net-envs
python setup.py develop
```

### 3. 安装 Python 依赖

```bash
pip install torch numpy gym visdom
pip install git+https://github.com/oxwhirl/smac.git
```

---

## 训练运行

查看所有可用参数：

```bash
python main.py --help
```

使用 `--comm_mask_zero` 可屏蔽通信（作为基线对比）。

### Predator-Prey 环境

| 场景 | 命令 |
|------|------|
| Medium (10 agents, 20×20) | `bash run_pp_medium.sh` |
| Hard (25 agents, 20×20) | `bash run_pp_hard.sh` |

### Traffic Junction 环境

| 场景 | 命令 |
|------|------|
| Easy (5 agents) | `bash run_tj_easy.sh` |
| Medium (10 agents) | `bash run_tj_medium.sh` |
| Hard (20 agents) | `bash run_tj_hard.sh` |

### StarCraft II (SMAC) 环境

| 场景 | 命令 |
|------|------|
| 10m_vs_11m | `bash run_smac.sh` |

训练好的模型会自动保存到 `saved/` 目录下。