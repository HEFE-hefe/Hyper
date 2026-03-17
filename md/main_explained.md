# main.py 逐行详细解释

> **背景**：这个文件是 HyperComm 项目的**程序入口（Entry Point）**，负责：
> 1. **参数解析**：通过 `argparse` 定义并解析所有超参数（训练、模型、环境、优化等）
> 2. **环境初始化**：根据 `--env_name` 加载对应的多智能体环境
> 3. **模型构建**：创建 `HyperComm` 策略网络
> 4. **训练循环**：调用 `Trainer`/`MultiProcessTrainer` 执行 epoch 级别的训练
> 5. **模型存取**：支持保存/加载检查点（checkpoint），以及 Visdom 可视化
>
> 运行方式：`python main.py --env_name traffic_junction --nagents 5 ...`

---

## 第 1-17 行：导入库

```python
1  | import sys                             # 系统相关（sys.exit、sys.flags.interactive）
2  | import time                            # 计时（记录每个 epoch 的耗时）
3  | import signal                          # 信号处理（捕获 Ctrl+C 优雅退出）
4  | import argparse                        # 命令行参数解析
5  | import os                              # 操作系统接口（os.makedirs、os._exit）
6  | from pathlib import Path               # 面向对象的路径操作（比 os.path 更易读）

8  | import numpy as np                     # NumPy（数学运算、打印精度设置）
9  | import torch                           # PyTorch 核心库
10 | import visdom                          # Visdom：实时训练曲线可视化工具
11 | import data                            # 项目环境加载模块（data.init()）
12 | from HyperComm import HyperComm        # HyperComm 策略网络（Actor-Critic）
13 | from utils import *                    # 工具函数（merge_stat, display_models 等）
14 | from action_utils import parse_action_args  # 动作参数解析工具
15 | from trainer import Trainer            # 单进程训练器
16 | from multi_processing import MultiProcessTrainer  # 多进程训练器
17 | import gym                             # OpenAI Gym（用于设置日志级别）
```

---

## 第 19-29 行：全局设置

```python
19 | if __name__ == '__main__':             # 只有直接运行此脚本时才执行（非 import）

21 |     gym.logger.set_level(40)           # 将 gym 日志级别设为 ERROR（屏蔽大量 WARNING）

23 |     torch.utils.backcompat.broadcast_warning.enabled = True
         # 启用广播兼容性警告：当张量维度不匹配时会发出 UserWarning
         # 帮助发现潜在的广播 bug

24 |     torch.utils.backcompat.keepdim_warning.enabled = True
         # 启用 keepdim 兼容性警告：
         # 旧版 PyTorch 中 mean/sum 默认 keepdim 行为不同

26 |     torch.set_default_tensor_type('torch.DoubleTensor')
         # 将默认张量类型设为 64 位双精度浮点数（float64）
         # 强化学习中奖励累积精度要求高，double 比 float 更稳定
         # 注意：这意味着所有 torch.tensor([...]) 默认是 DoubleTensor

28 |     torch.multiprocessing.set_start_method('spawn', force=True)
         # 多进程启动方式设为 'spawn'（而非默认的 'fork'）
         # 'spawn'：每个子进程从头创建 Python 解释器（更安全，与 CUDA 兼容）
         # 'fork'：复制父进程内存（在 macOS/Linux 上会与 CUDA 发生死锁）
         # force=True：即使已设置过也强制覆盖
```

---

# 第一部分：命令行参数定义

## 第 32-36 行：创建解析器

```python
32 |     parser = argparse.ArgumentParser(
               description='HyperComm: Multi agent communication on Hypergraph')
         # 创建参数解析器，description 显示在 --help 输出中
```

---

## 第 38-49 行：训练相关参数

```python
38 |     # training
39 |     parser.add_argument('--num_epochs', default=100, type=int,
40 |                         help='number of training epochs')
         # 总训练 epoch 数（默认 100）
         # 每个 epoch 包含 epoch_size 次参数更新

41 |     parser.add_argument('--epoch_size', type=int, default=10,
42 |                         help='number of update iterations in an epoch')
         # 每个 epoch 内的参数更新次数（默认 10）
         # 每次更新对应一次 train_batch 调用

43 |     parser.add_argument('--batch_size', type=int, default=500,
44 |                         help='number of steps before each update (per thread)')
         # 每次参数更新所用的时间步数（默认 500）
         # 每个线程独立收集 500 步，多进程时总数据量 = batch_size * nprocesses

45 |     parser.add_argument('--nprocesses', type=int, default=16,
46 |                         help='How many processes to run')
         # 并行进程数（默认 16）
         # 多进程可以大幅加速数据收集（CPU 并行）

48 |     # gpu
49 |     parser.add_argument('--gpu', type=int, default=0)
         # 使用哪块 GPU（默认 0）；设为 -1 则使用 CPU
```

---

## 第 52-100 行：模型结构相关参数

```python
52 |     parser.add_argument('--hid_size', default=64, type=int,
53 |                         help='hidden layer size')
         # LSTM 隐状态维度 / 大部分中间层的宽度（默认 64）

54 |     parser.add_argument('--qk_hid_size', default=128, type=int,
55 |                         help='query and key size')
         # 超图编码器中 Query/Key 的投影维度（默认 128）
         # 用于 HyperGraph.wq / HyperGraph.wk

56 |     parser.add_argument('--directed', action='store_true', default=False,
57 |                         help='whether the communication graph is directed')
         # 通信图是否有向（默认无向）
         # 有向：智能体 A 可向 B 发送消息，但 B 不一定回复 A

58 |     parser.add_argument('--self_loop_type1', default=2, type=int, ...)
         # 第一个 GAT 层的自环类型
         # 0: 强制无自环，1: 强制有自环，2: 由通信图决定

60 |     parser.add_argument('--self_loop_type2', default=2, type=int, ...)
         # 第二个 GAT 层的自环类型（同上）

62 |     parser.add_argument('--gat_num_heads', default=1, type=int,
63 |                         help='number of heads in gat layers except the last one')
         # 非输出层 GAT 的注意力头数（默认 1）

64 |     parser.add_argument('--gat_num_heads_out', default=1, type=int,
65 |                         help='number of heads in output gat layer')
         # 输出 GAT 层的注意力头数（默认 1）

66 |     parser.add_argument('--gat_hid_size', default=64, type=int,
67 |                         help='hidden size of one head in gat')
         # GAT 每个头的隐藏维度（默认 64）

68 |     parser.add_argument('--ge_num_heads', default=4, type=int,
69 |                         help='number of heads in the gat encoder')
         # GAT 编码器的注意力头数（默认 4）
         # GAT 编码器（use_gat_encoder=True 时使用）在超图生成前做特征提取

70 |     parser.add_argument('--first_gat_normalize', action='store_true', default=False, ...)
         # 是否归一化第一个 GAT 层的注意力系数（默认否）

72 |     parser.add_argument('--second_gat_normalize', action='store_true', default=False, ...)
         # 是否归一化第二个 GAT 层的注意力系数

74 |     parser.add_argument('--gat_encoder_normalize', action='store_true', default=False, ...)
         # 是否归一化 GAT 编码器的注意力系数
         # 注：完全图输入时已自动归一化，此参数控制其他情况

76 |     parser.add_argument('--use_gat_encoder', action='store_true', default=False, ...)
         # 是否在学习第一张通信图前使用 GAT 编码器

78 |     parser.add_argument('--gat_encoder_out_size', default=64, type=int, ...)
         # GAT 编码器输出维度（默认 64）

80 |     parser.add_argument('--first_graph_complete', action='store_true', default=False, ...)
         # 第一轮通信是否用全连接图（完全图），不学习图结构

82 |     parser.add_argument('--second_graph_complete', action='store_true', default=False, ...)
         # 第二轮通信是否用全连接图

84 |     parser.add_argument('--learn_second_graph', action='store_true', default=False, ...)
         # 第二轮通信时是否学习新的通信图结构

86 |     parser.add_argument('--message_encoder', action='store_true', default=False, ...)
         # 是否对通信消息编码（压缩后传输，类似信源编码）

88 |     parser.add_argument('--message_decoder', action='store_true', default=False, ...)
         # 是否对收到的消息解码（与 message_encoder 配对使用）

90 |     parser.add_argument('--nagents', type=int, default=1, ...)
         # 智能体数量 N（默认 1，实际使用时通过 --nagents 5 等指定）

91 |     parser.add_argument('--mean_ratio', default=0, type=float,
92 |                         help='how much coooperative to do? 1.0 means fully cooperative')
         # 合作程度（0~1，默认 0）
         # 0.0: 完全个体（每个智能体只看自己的奖励）
         # 1.0: 完全合作（共享奖励均值）
         # 对应 trainer.py 中的折扣回报混合公式

93 |     parser.add_argument('--detach_gap', default=10000, type=int,
94 |                         help='detach hidden state and cell state for rnns at this interval')
         # TBPTT 截断间隔（默认 10000，即实际上不截断）
         # 每隔此步数截断 LSTM 的梯度传播

95 |     parser.add_argument('--comm_init', default='uniform', type=str, ...)
         # 通信权重初始化方式（uniform 均匀分布 / zeros 全零）

96 |     parser.add_argument('--advantages_per_action', default=False, action='store_true', ...)
         # 是否为每个动作头分别乘以优势（更细粒度的策略梯度）

97 |     parser.add_argument('--comm_mask_zero', action='store_true', default=False, ...)
         # 是否屏蔽所有通信（消融实验：测试无通信基线）
```

---

## 第 101-116 行：优化和环境参数

```python
101 |    # optimization
102 |    parser.add_argument('--gamma', type=float, default=1.0, ...)
          # 折扣因子 γ（默认 1.0，即无折扣 → 等价于 MC 回报）
          # γ < 1 时更关注近期奖励；γ=1 时等权对待所有时间步奖励

103 |    parser.add_argument('--seed', type=int, default=-1, ...)
          # 随机种子（-1 表示自动随机生成）

104 |    parser.add_argument('--normalize_rewards', action='store_true', default=False, ...)
          # 是否对每个 batch 内的优势函数做标准化（零均值，单位方差）

105 |    parser.add_argument('--lrate', type=float, default=0.001, ...)
          # 学习率（默认 0.001），传给 RMSprop 优化器

106 |    parser.add_argument('--entr', type=float, default=0, ...)
          # 熵正则化系数 β（默认 0，即不使用）
          # 对应总损失公式中的 -β * H(π) 项

107 |    parser.add_argument('--value_coeff', type=float, default=0.01, ...)
          # Critic（价值）损失的权重 λ（默认 0.01）
          # 对应总损失公式中的 λ * L_critic 项

109 |    # environment
110 |    parser.add_argument('--env_name', default="grf", ...)
          # 环境名称（如 predator_prey, traffic_junction, grf）
          # 传给 data.init() 加载对应环境

111 |    parser.add_argument('--max_steps', default=20, type=int, ...)
          # 每局最大步数（默认 20），超过则强制结束

112 |    parser.add_argument('--nactions', default='1', type=str, ...)
          # 动作数量（字符串格式，支持多动作头如 '5,5'）

113 |    parser.add_argument('--action_scale', default=1.0, type=float, ...)
          # 动作输出缩放因子（连续动作空间时使用）
```

---

## 第 116-130 行：其他参数（可视化、存取等）

```python
116 |    # other
117 |    parser.add_argument('--plot', action='store_true', default=False, ...)
          # 是否启用 Visdom 实时可视化训练曲线（默认关闭）

118 |    parser.add_argument('--plot_env', default='main', type=str, ...)
          # Visdom 的环境名称（用于区分不同实验的曲线）

119 |    parser.add_argument('--plot_port', default='8097', type=str, ...)
          # Visdom 服务器端口（默认 8097）

120 |    parser.add_argument('--save', action="store_true", default=False, ...)
          # 是否在训练结束后保存模型（默认不保存）

121 |    parser.add_argument('--save_every', default=0, type=int, ...)
          # 每隔多少 epoch 保存一次检查点（0 表示不定期保存）

122 |    parser.add_argument('--load', default='', type=str, ...)
          # 加载模型的路径（空字符串表示不加载，从头训练）

123 |    parser.add_argument('--display', action="store_true", default=False, ...)
          # 是否可视化渲染环境（开启会大幅降低速度）

124 |    parser.add_argument('--random', action='store_true', default=False, ...)
          # 是否使用随机策略（消融实验：测试随机基线）
```

---

# 第二部分：初始化阶段

## 第 127-145 行：解析参数与环境初始化

```python
127 |    init_args_for_env(parser)          # 为特定环境添加额外参数（如 predator_prey 的 prob 等）
          # init_args_for_env: 来自 utils.py，根据环境名称动态添加环境专属参数

128 |    args = parser.parse_args()         # 解析所有命令行参数，返回 Namespace 对象

130 |    args.nfriendly = args.nagents      # 友方智能体 = 智能体总数（初始值）

131 |    if hasattr(args, 'enemy_comm') and args.enemy_comm:
132 |        if hasattr(args, 'nenemies'):
133 |            args.nagents += args.nenemies
              # 如果环境有敌方智能体且启用了敌方通信，
              # 将敌方数量加入总智能体数（nagents 变为友方+敌方）
134 |        else:
135 |            raise RuntimeError("Env. needs to pass argument 'nenemy'.")
              # 启用了敌方通信但环境没提供敌方数量 → 报错

137 |    if args.env_name == 'grf':         # grf = Google Research Football 环境
138 |        render = args.render           # 临时保存 render 参数
139 |        args.render = False            # 初始化时强制关闭渲染（避免慢速初始化）

140 |    env = data.init(args.env_name, args, False)
          # 创建环境实例
          # data.init(name, args, vision): 根据名称加载对应环境
          # False: vision 参数（视野范围，用于 predator_prey）

142 |    args.obs_size = env.observation_dim   # 从环境获取观测维度
          # 例如：traffic_junction 中 obs_size = 28

143 |    args.num_actions = env.num_actions    # 从环境获取动作数量
          # 例如：traffic_junction 中 num_actions = 2（停止/前进）

145 |    if not isinstance(args.num_actions, (list, tuple)):
146 |        args.num_actions = [args.num_actions]   # 统一包装为列表（支持多动作头）
147 |    args.dim_actions = env.dim_actions    # 动作头数量（多离散动作时 > 1）

149 |    parse_action_args(args)             # 进一步处理动作参数（如计算 action space 大小）
```

---

## 第 151-160 行：随机种子与模型创建

```python
151 |    if args.seed == -1:
152 |        args.seed = np.random.randint(0, 10000)
          # 自动生成随机种子（0~9999）
          # 使每次运行有不同的随机性，同时保留可复现的可能（打印 seed 供记录）

153 |    torch.manual_seed(args.seed)        # 设置 PyTorch 随机种子（保证可复现性）

155 |    print(args)                          # 打印所有参数（方便记录实验配置）

157 |    policy_net = HyperComm(args)
          # 创建 HyperComm 策略网络（Actor-Critic）
          # 内部包含：obs_encoder, lstm_cell, Hypergraph_Encoder, GAT distributer,
          #           message_encoder/decoder（可选）, action_heads, value_head

159 |    if not args.display:
160 |        display_models([policy_net])     # 打印模型结构摘要（display 模式下跳过，保持终端整洁）
```

---

## 第 162-175 行：多进程共享参数与训练器创建

```python
162 |    for p in policy_net.parameters():
163 |        p.data.share_memory_()
          # 让所有模型参数共享内存（PyTorch 多进程机制）
          # share_memory_(): 将张量移至共享内存区域
          # 效果：所有子进程共享同一份参数，但梯度不共享（Hogwild 风格）
          # 必须在 MultiProcessTrainer 之前调用

165 |    disp_trainer = Trainer(args, policy_net, data.init(args.env_name, args, False))
          # 创建一个专用于可视化的 Trainer（与训练 Trainer 独立）

166 |    disp_trainer.display = True          # 打开渲染
167 |    def disp():
168 |        x = disp_trainer.get_episode()   # 运行一局并渲染（供交互调试使用）

170 |    if args.env_name == 'grf':
171 |        args.render = render             # 恢复 grf 环境的 render 设置

172 |    if args.nprocesses > 1:
173 |        trainer = MultiProcessTrainer(args, lambda: Trainer(args, policy_net,
                  data.init(args.env_name, args)))
          # 多进程训练：每个子进程创建独立的 Trainer 和 env 实例
          # lambda: 延迟创建，确保每个子进程有自己的 env（env 通常不可 fork/pickle）
174 |    else:
175 |        trainer = Trainer(args, policy_net, data.init(args.env_name, args))
          # 单进程训练：直接创建一个 Trainer
```

**多进程与单进程对比**：

| 场景 | 类型 | 特点 |
|------|------|------|
| `nprocesses > 1` | `MultiProcessTrainer` | 并行收集数据，CPU 利用率高 |
| `nprocesses == 1` | `Trainer` | 简单调试方便，速度慢 |
| 共同点 | 共享 `policy_net` | 参数更新同步（共享内存） |

---

## 第 177-192 行：日志系统初始化

```python
177 |    log = dict()
178 |    log['epoch'] = LogField(list(), False, None, None)
          # epoch 序号：不做归一化，直接存整数

179 |    log['reward'] = LogField(list(), True, 'epoch', 'num_episodes')
          # 奖励：按 num_episodes 归一化（即每局平均奖励）
          # LogField(data, plot, x_axis, divide_by)
          # plot=True: 在 Visdom 中绘制
          # x_axis='epoch': 横轴是 epoch
          # divide_by='num_episodes': 除以总 episode 数得到平均值

180 |    log['enemy_reward'] = LogField(list(), True, 'epoch', 'num_episodes')
          # 敌方奖励（仅敌方通信模式下有值）

181 |    log['success'] = LogField(list(), True, 'epoch', 'num_episodes')
          # 成功率（任务成功的 episode 比例）

182 |    log['steps_taken'] = LogField(list(), True, 'epoch', 'num_episodes')
          # 平均每局步数（越少越好，说明越快完成任务）

183 |    log['add_rate'] = LogField(list(), True, 'epoch', 'num_episodes')
          # Add Rate（traffic_junction 专属：车辆添加速率）

184 |    log['comm_action'] = LogField(list(), True, 'epoch', 'num_steps')
          # 通信动作（按 num_steps 归一化）

185 |    log['enemy_comm'] = LogField(list(), True, 'epoch', 'num_steps')
          # 敌方通信动作

186 |    log['value_loss'] = LogField(list(), True, 'epoch', 'num_steps')
          # Critic（价值）损失（按步数归一化）

187 |    log['action_loss'] = LogField(list(), True, 'epoch', 'num_steps')
          # Actor（策略梯度）损失

188 |    log['entropy'] = LogField(list(), True, 'epoch', 'num_steps')
          # 策略熵（越大说明探索越充分）
```

---

## 第 190-197 行：Visdom 和模型保存路径配置

```python
190 |    if args.plot:
191 |        vis = visdom.Visdom(env=args.plot_env, port=args.plot_port)
          # 连接 Visdom 服务器
          # 使用前需先在终端运行：python -m visdom.server
          # 然后打开浏览器 http://localhost:8097 查看实时曲线

193 |    model_dir = Path('./saved') / args.env_name
          # 模型保存根目录：./saved/<env_name>/
          # 例如：./saved/traffic_junction/

194 |    if args.env_name == 'grf':
195 |        model_dir = model_dir / args.scenario
          # grf 环境还按场景分子目录
          # 例如：./saved/grf/academy_pass_and_shoot_with_keeper/

196 |    if not model_dir.exists():
197 |        curr_run = 'run1'              # 目录不存在，从 run1 开始
198 |    else:
199 |        exst_run_nums = [int(str(folder.name).split('run')[1])
                  for folder in model_dir.iterdir()
                  if str(folder.name).startswith('run')]
          # 扫描已有的 run 目录，提取编号列表
          # 例如：['run1', 'run3', 'run5'] → [1, 3, 5]

200 |        if len(exst_run_nums) == 0:
201 |            curr_run = 'run1'
202 |        else:
203 |            curr_run = 'run%i' % (max(exst_run_nums) + 1)
               # 自动递增编号：当前最大编号 + 1
               # 效果：每次运行产生独立的保存目录，互不覆盖

205 |    run_dir = model_dir / curr_run     # 本次运行的完整保存路径
          # 例如：./saved/traffic_junction/run6/
```

**自动编号原理图示**：

```
./saved/traffic_junction/
  ├── run1/  (已存在)
  ├── run2/  (已存在)
  └── run4/  (已存在)
  
exst_run_nums = [1, 2, 4]
max = 4
curr_run = 'run5'  ← 新建
```

---

# 第三部分：核心函数定义

## 第 207-255 行：`run()` - 训练主循环

```python
207 |    def run(num_epochs):
           # 执行完整的训练过程
           # num_epochs: 总 epoch 数（来自 args.num_epochs）

208 |        num_episodes = 0               # 累计总 episode 数（用于日志显示）

209 |        if args.save:
210 |            os.makedirs(run_dir)        # 创建本次运行的保存目录（run1/ run2/ 等）

211 |        for ep in range(num_epochs):    # 外层循环：epoch
212 |            epoch_begin_time = time.time()   # 记录 epoch 开始时间
213 |            stat = dict()               # 本 epoch 的统计汇总

214 |            for n in range(args.epoch_size):     # 内层循环：每 epoch 内的多次更新
215 |                if n == args.epoch_size - 1 and args.display:
216 |                    trainer.display = True   # 最后一次更新时渲染（需要 --display 参数）

217 |                s = trainer.train_batch(ep)  # 一次完整训练步骤（收集→计算→更新）
218 |                print('batch: ', n)           # 打印当前 batch 序号（调试用）
219 |                merge_stat(s, stat)           # 累加本次统计到 epoch 统计
220 |                trainer.display = False       # 关闭渲染标志
```

**训练层级结构**：

```
run(num_epochs)
│
└── for ep in range(num_epochs):          ← epoch 循环（外层）
    └── for n in range(epoch_size):       ← update 循环（内层）
        └── trainer.train_batch(ep)
            ├── run_batch()               ← 收集 batch_size 步数据
            │   └── get_episode() × 若干次
            ├── compute_grad()            ← 计算 Actor-Critic 损失
            └── optimizer.step()         ← 参数更新
```

```python
221 |            epoch_time = time.time() - epoch_begin_time  # 计算 epoch 耗时

222 |            epoch = len(log['epoch'].data) + 1    # 当前 epoch 编号（从 1 开始）
223 |            num_episodes += stat['num_episodes']  # 累计 episode 总数

224 |            for k, v in log.items():
225 |                if k == 'epoch':
226 |                    v.data.append(epoch)           # 记录 epoch 编号
227 |                else:
228 |                    if k in stat and v.divide_by is not None \
                              and stat[v.divide_by] > 0:
229 |                        stat[k] = stat[k] / stat[v.divide_by]
                          # 归一化：例如 reward / num_episodes = 每局平均奖励
230 |                    v.data.append(stat.get(k, 0))
                          # stat.get(k, 0): 如果某指标不存在则记为 0
```

```python
232 |            np.set_printoptions(precision=2)   # NumPy 打印小数点后 2 位
233 |            print('Epoch {}'.format(epoch))
234 |            print('Episode: {}'.format(num_episodes))
235 |            print('Reward: {}'.format(stat['reward']))
236 |            print('Time: {:.2f}s'.format(epoch_time))
               # 标准化的训练进度打印格式
               # Reward 打印累积奖励（因为已经 / num_episodes，所以是平均值）

238-248:        # 按需打印各环境专属指标：
               # 'enemy_reward': 有敌方时打印
               # 'add_rate':      traffic_junction 专属（交通流量）
               # 'success':       任务成功率
               # 'steps_taken':   平均用时
               # 'comm_action':   通信动作统计
               # 'enemy_comm':    敌方通信动作
```

```python
250 |            if args.plot:
251 |                for k, v in log.items():
252 |                    if v.plot and len(v.data) > 0:
253 |                        vis.line(np.asarray(v.data),
                                  np.asarray(log[v.x_axis].data[-len(v.data):]),
                                  win=k, opts=dict(xlabel=v.x_axis, ylabel=k))
                  # 向 Visdom 发送折线图数据
                  # vis.line(Y, X, win, opts):
                  #   Y: 纵轴数据（如 reward 列表）
                  #   X: 横轴数据（如 epoch 列表）
                  #   win: 图表窗口名称（每个指标一个窗口）

254 |            if args.save_every and ep and args.save and (ep+1) % args.save_every == 0:
255 |                save(final=False, epoch=ep+1)
               # 定期保存检查点
               # 条件：save_every > 0 且 不是第 0 个 epoch 且启用 save 且整除
               # 命名：model_ep{epoch}.pt（非最终模型）

256 |            if args.save:
257 |                save(final=True)
               # 每个 epoch 结束都覆盖保存最终模型（model.pt）
               # 这样即使中途终止，也能保留最新进度
```

---

## 第 259-270 行：`save()` 和 `load()` - 模型存取

```python
259 |    def save(final, epoch=0):
           # 保存检查点
           # final=True→ model.pt（覆盖）
           # final=False→ model_ep{epoch}.pt（存档）

260 |        d = dict()
261 |        d['policy_net'] = policy_net.state_dict()
             # 保存策略网络所有参数（权重、偏置等）

262 |        d['log'] = log
             # 保存训练日志（所有历史指标数据）

263 |        d['trainer'] = trainer.state_dict()
             # 保存优化器状态（学习率、动量等）
             # 包含优化器状态才能从断点精确续训

264 |        if final:
265 |            torch.save(d, run_dir / 'model.pt')      # 最终模型
266 |        else:
267 |            torch.save(d, run_dir / ('model_ep%i.pt' % (epoch)))   # 检查点

269 |    def load(path):
270 |        d = torch.load(path)           # 从磁盘加载检查点字典

271 |        policy_net.load_state_dict(d['policy_net'])  # 恢复网络参数
272 |        log.update(d['log'])           # 恢复训练日志
273 |        trainer.load_state_dict(d['trainer'])        # 恢复优化器状态
```

**保存文件结构**：

```
./saved/traffic_junction/run6/
  ├── model.pt           ← 每 epoch 末覆盖（始终是最新）
  ├── model_ep10.pt      ← save_every=10 时的定期检查点
  └── model_ep20.pt
```

---

## 第 275-291 行：信号处理与程序入口

```python
275 |    def signal_handler(signal, frame):
276 |        print('You pressed Ctrl+C! Exiting gracefully.')
277 |        if args.display:
278 |            env.end_display()           # 关闭渲染窗口
279 |        sys.exit(0)                     # 干净退出（不留僵尸进程）

281 |    signal.signal(signal.SIGINT, signal_handler)
          # 注册 Ctrl+C（SIGINT 信号）的处理函数
          # 如果不注册，Ctrl+C 可能导致子进程无法正确清理

283 |    if args.load != '':
284 |        load(args.load)                # 如果指定了 --load 路径，加载模型
          # 加载后继续从当前参数训练（续训场景）

286 |    run(args.num_epochs)               # ← 正式开始训练！

287 |    if args.display:
288 |        env.end_display()              # 训练结束，关闭渲染

290 |    if args.save:
291 |        save(final=True)               # 训练结束，保存最终模型

293 |    if sys.flags.interactive == 0 and args.nprocesses > 1:
294 |        trainer.quit()                 # 发送退出信号给所有子进程
295 |        import os
296 |        os._exit(0)
          # 强制退出进程（os._exit 跳过 Python 清理流程）
          # 背景：多进程有时会出现子进程无法正常退出的情况
          # sys.flags.interactive == 0: 非交互式模式（正常脚本运行时为 0）
          # 如果是 interactive 模式（如 Jupyter），则不强制退出
```

---

## 总结：`main.py` 整体流程

```
python main.py [--args...]
│
├── [全局设置] torch.DoubleTensor, spawn, gym.logger
│
├── [参数解析] argparse → args（所有超参数）
│
├── [环境初始化] data.init() → env
│   ├── args.obs_size ← env.observation_dim
│   └── args.num_actions ← env.num_actions
│
├── [模型创建] HyperComm(args) → policy_net
│
├── [训练器创建]
│   ├── nprocesses > 1 → MultiProcessTrainer（并行）
│   └── nprocesses = 1 → Trainer（单进程）
│
├── [可选：加载检查点] load(args.load)
│
├── run(num_epochs)
│   └── for ep in range(num_epochs):
│       ├── for n in range(epoch_size):
│       │   └── trainer.train_batch(ep)
│       ├── 打印统计（reward, success, steps...）
│       ├── Visdom 可视化（--plot）
│       └── 定期保存（--save_every）
│
├── [可选：保存模型] save(final=True)
│
└── [多进程清理] trainer.quit() + os._exit(0)
```

**关键超参数速查表**：

| 参数 | 默认值 | 作用 |
|------|--------|------|
| `--num_epochs` | 100 | 总训练 epoch 数 |
| `--epoch_size` | 10 | 每 epoch 更新次数 |
| `--batch_size` | 500 | 每次更新的时间步数 |
| `--nprocesses` | 16 | 并行数据收集进程数 |
| `--nagents` | 1 | 智能体数量 |
| `--hid_size` | 64 | LSTM/网络隐藏层宽度 |
| `--gamma` | 1.0 | 折扣因子 |
| `--lrate` | 0.001 | RMSprop 学习率 |
| `--mean_ratio` | 0 | 合作程度（0=个体, 1=完全合作） |
| `--entr` | 0 | 熵正则化系数 |
| `--value_coeff` | 0.01 | Critic 损失权重 |
| `--detach_gap` | 10000 | TBPTT 截断间隔 |
