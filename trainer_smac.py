from collections import namedtuple
from inspect import getargspec
import numpy as np
import torch
from torch import optim
import torch.nn as nn
from utils import *
from action_utils import *
from torch.optim.lr_scheduler import StepLR

# 每个时间步收集的数据字段
# state/next_state: 当前/下一观测
# action: 采样到的动作索引
# action_out: 策略网络输出的动作分布（log 概率）
# value: Critic 估计的状态价值 V(s)
# episode_mask: 1=回合未结束，0=回合已结束（用于截断折扣回报）
# episode_mini_mask: 1=子任务未完成，0=已完成（进一步截断 ncoop 回报）
# reward: 环境返回的奖励
# misc: 杂项（如 alive_mask）
Transition = namedtuple('Transition', ('state', 'action', 'action_out', 'value', 'episode_mask', 'episode_mini_mask', 'next_state', 'reward', 'misc'))
# Transition = namedtuple('Transition', ('state', 'action', 'action_out', 'value', 'episode_mask', 'episode_mini_mask', 'next_state', 'reward', 'misc', 'entropy_loss'))


class SMACTrainer(object):
    def __init__(self, args, policy_net, env):
        self.args = args                          # 保存超参数（学习率、智能体数量等）
        self.policy_net = policy_net              # 保存策略网络（Actor-Critic）
        self.num_agents = args.nagents            # 【与 Trainer 的区别】额外缓存智能体数量
                                                  # 用于固定 episode_mask 的形状（SMAC 智能体数固定）
        self.env = env                            # 保存 SMAC 环境对象
        self.display = False                      # 是否可视化渲染（默认关闭）
        self.last_step = False                    # 是否是 batch 中最后一局（用于控制可视化）

        # RMSprop 优化器（强化学习的标准选择，比 Adam 对非平稳分布更稳定）
        self.optimizer = optim.RMSprop(policy_net.parameters(),
            lr = args.lrate, alpha=0.97, eps=1e-6)

        # 【与 Trainer 的区别】gamma=0.997（比 trainer.py 的 0.99 衰减更慢）
        # 原因：SMAC episode 通常更长，需要更慢的学习率衰减保持充足的学习能力
        self.scheduler = StepLR(self.optimizer, step_size=1, gamma=0.997)

        # 保存所有参数引用，用于后续手动梯度归一化（除以总步数）
        self.params = [p for p in self.policy_net.parameters()]
        
        # 设备选择：GPU（按编号）或 CPU
        self.device = torch.device('cuda', index=args.gpu) if args.gpu >= 0 and torch.cuda.is_available() else torch.device('cpu')

    def get_episode(self, epoch):
        """
        运行一局完整的 SMAC 游戏，收集轨迹数据。

        输入：
            epoch: 当前训练 epoch 数（某些环境根据训练阶段调整难度）
        输出：
            episode: Transition 列表，每个元素是一个时间步的完整数据
            stat: 统计字典（总奖励、步骤数、胜率等）
        """
        episode = []

        # 函数内省：检查 env.reset() 是否接受 epoch 参数，兼容多种环境接口
        reset_args = getargspec(self.env.reset).args
        if 'epoch' in reset_args:
            state = self.env.reset(epoch)   # 传入 epoch（环境可能随训练阶段变化难度）
        else:
            state = self.env.reset()         # 普通重置
        state = state.to(self.device)        # 将观测迁移到目标设备（CPU/GPU）

        # 双重条件：只在 display=True 且是 batch 最后一局时才渲染（避免性能下降）
        should_display = self.display and self.last_step
        if should_display:
            self.env.display()

        stat = dict()    # 统计字典：累积奖励、步数、胜率等
        info = dict()    # 环境每步返回的附加信息（alive_mask 等）
        switch_t = -1    # 未使用的历史遗留变量

        # 初始化 LSTM 隐状态占位符（t=0 时会被 init_hidden() 替换）
        prev_hid = torch.zeros(1, self.args.nagents, self.args.hid_size, device=self.device)

        # 【与 Trainer 的关键区别】
        # Trainer:     for t in range(max_steps)  → 固定上限步数
        # SMACTrainer: while not terminated        → 由环境自身控制何时结束
        # 原因：SMAC 的 episode 长度由游戏逻辑决定（单位全部消灭或超时），不是固定步数
        terminated = False
        t = 0
        while not terminated:
            misc = dict()   # 每步的杂项信息容器（存放 alive_mask 等）

            # 只在第一步初始化 LSTM 隐状态，保证每局从纯净记忆开始
            if t == 0:
                prev_hid = self.policy_net.init_hidden(batch_size=state.shape[0])

            # 构造策略网络输入并执行前向传播
            x = [state, prev_hid]
            action_out, value, prev_hid = self.policy_net(x, info)
            # Actor 输出: action_out（动作分布 log 概率）
            # Critic 输出: value（状态价值估计 V(s_t)）
            # LSTM 输出:  prev_hid（更新后的隐状态，传给下一步）

            # TBPTT（截断时间反向传播）：每隔 detach_gap 步截断梯度链
            # 防止超长序列导致内存溢出或梯度消失/爆炸
            if (t + 1) % self.args.detach_gap == 0:
                prev_hid = (prev_hid[0].detach(), prev_hid[1].detach())

            # 【SMAC 专属】获取当前时刻每个智能体的可用动作掩码
            # SMAC 中每步可用动作不同（受单位存活/冷却状态影响）
            # 例如：已死亡的单位可用动作只剩 [no_op]，不能攻击
            avail_actions = None
            if hasattr(self.env, 'get_avail_actions'):
                avail_actions = self.env.get_avail_actions()
                # [n_agents, n_actions] → [1, n_agents, n_actions]（增加 batch 维）
                avail_actions = torch.tensor(avail_actions, device=self.device).unsqueeze(0)

            # 【SMAC 专属】将 avail_actions 传入 select_action，屏蔽非法动作后再采样
            # Trainer 的 select_action 不传 avail_actions（通用环境无此约束）
            action = select_action(self.args, action_out, avail_actions)
            # 将动作索引转为环境可接受格式
            action, actual = translate_action(self.args, self.env, action)

            # 执行动作，SMAC 返回 terminated（而非 done）
            next_state, reward, terminated, info = self.env.step(actual)

            # 存活掩码：屏蔽已死亡智能体的损失
            if 'alive_mask' in info:
                misc['alive_mask'] = info['alive_mask'].reshape(reward.shape)
            else:
                # 【与 Trainer 的区别】用 self.num_agents 而非 reward.shape
                # SMAC 奖励是标量，无法用 reward.shape 推断智能体数，用缓存值更安全
                misc['alive_mask'] = np.ones(self.num_agents)

            # 【与 Trainer 的区别】直接累积全部 reward，不做 [:nfriendly] 切片
            # SMAC 的 reward 是团队共享标量（所有友方共享同一个奖励值），无需区分友敌
            stat['reward'] = stat.get('reward', 0) + reward
            if hasattr(self.args, 'enemy_comm') and self.args.enemy_comm:
                stat['enemy_reward'] = stat.get('enemy_reward', 0) + reward[self.args.nfriendly:]

            # 【与 Trainer 的区别】掩码形状用 self.num_agents（固定整数）而非 reward.shape
            episode_mask = np.ones(self.num_agents)       # 默认：回合未结束
            episode_mini_mask = np.ones(self.num_agents)  # 默认：所有智能体未完成子任务

            if terminated:
                episode_mask = np.zeros(self.num_agents)  # 回合结束：截断未来价值
            else:
                if 'is_completed' in info:
                    # is_completed=1 表示已完成子任务 → mini_mask=0（停止累积奖励）
                    episode_mini_mask = 1 - info['is_completed'].reshape(-1)

            if should_display:
                self.env.display()

            # 打包当前时间步所有数据为 Transition 命名元组，加入轨迹列表
            trans = Transition(state, action, action_out, value, episode_mask, episode_mini_mask, next_state, reward, misc)
            episode.append(trans)
            state = next_state   # 推进到下一时间步
            if terminated:
                break
            
            t += 1   # 【与 Trainer 的区别】手动递增 t（while 循环不自动递增）
            
            
        # 记录本局实际运行步数（while 循环下 t 是最后一步下标）
        stat['num_steps'] = t + 1
        stat['steps_taken'] = stat['num_steps']  # 别名，历史兼容

        # 某些环境在整局结束后还有额外的终局奖励（如任务成功奖励）
        if hasattr(self.env, 'reward_terminal'):
            reward = self.env.reward_terminal()
            # _replace(): 命名元组不可变，创建新对象并只替换 reward 字段
            episode[-1] = episode[-1]._replace(reward = episode[-1].reward + reward)
            stat['reward'] = stat.get('reward', 0) + reward[:self.args.nfriendly]
            if hasattr(self.args, 'enemy_comm') and self.args.enemy_comm:
                stat['enemy_reward'] = stat.get('enemy_reward', 0) + reward[self.args.nfriendly:]

        # 合并环境内部统计（如 SMAC 的胜率 win_rate、击杀数等）
        if hasattr(self.env, 'get_stat'):
            merge_stat(self.env.get_stat(), stat)
        return (episode, stat)

    def compute_grad(self, batch):
        """
        从 batch 数据中计算 Actor-Critic 总损失并反向传播。
        与 trainer.py 的 compute_grad 逻辑完全相同，SMAC 的差异已在 get_episode 中处理。

        输入：
            batch: Transition 命名元组（每个字段是列表，包含所有时间步的数据）
        输出：
            stat: 统计字典（action_loss、value_loss、entropy）
        """
        stat = dict()
        # 每个动作头的离散动作数（SMAC 中通常为单头，动作数约为 6+敌人数）
        num_actions = self.args.num_actions
        # 动作头数量（SMAC 通常为 1）
        dim_actions = self.args.dim_actions

        n = self.args.nagents
        batch_size = len(batch.state)

        rewards = torch.tensor(batch.reward, device=self.device)              # [batch_size, n]
        episode_masks = torch.tensor(batch.episode_mask, device=self.device)   # [batch_size, n]
        episode_mini_masks = torch.tensor(batch.episode_mini_mask, device=self.device)  # [batch_size, n]
        actions = torch.tensor(batch.action, device=self.device)
        # 重塑动作：[batch_size, n, dim_actions]
        actions = actions.transpose(1, 2).view(-1, n, dim_actions)

        # 拼接所有时间步的价值估计：[batch_size, n, 1]
        values = torch.cat(batch.value, dim=0)
        # 按动作头分组，每头拼接所有时间步
        action_out = list(zip(*batch.action_out))
        action_out = [torch.cat(a, dim=0) for a in action_out]

        # 提取每步的存活掩码，展平为 [batch_size * n]
        alive_masks = torch.tensor(np.concatenate([item['alive_mask'] for item in batch.misc]), device=self.device).view(-1)

        # 协作回报（共享奖励均值）和非协作回报（个体奖励）
        coop_returns = torch.empty(batch_size, n, device=self.device)
        ncoop_returns = torch.empty(batch_size, n, device=self.device)
        returns = torch.empty(batch_size, n, device=self.device)    # 最终混合回报
        deltas = torch.empty(batch_size, n, device=self.device)     # 未使用（历史遗留）
        advantages = torch.empty(batch_size, n, device=self.device) # 优势函数 A(s,a)
        values = values.view(batch_size, n)

        prev_coop_return = 0
        prev_ncoop_return = 0
        prev_value = 0
        prev_advantage = 0

        # 倒序计算折扣回报（标准 MC/TD 做法）
        for i in reversed(range(rewards.size(0))):
            # 协作回报：R_t = r_t + γ * R_{t+1} * episode_mask
            # episode_mask=0（done）时截断未来价值
            coop_returns[i] = rewards[i] + self.args.gamma * prev_coop_return * episode_masks[i]
            # 非协作回报：额外乘 episode_mini_mask
            # 某智能体完成子任务后（mini_mask=0），停止累积其未来奖励
            ncoop_returns[i] = rewards[i] + self.args.gamma * prev_ncoop_return * episode_masks[i] * episode_mini_masks[i]

            prev_coop_return = coop_returns[i].clone()   # .clone() 防止 in-place 影响计算图
            prev_ncoop_return = ncoop_returns[i].clone()

            # 混合回报：mean_ratio 控制合作程度（SMAC 通常设为 1.0，即完全合作）
            # returns = α * mean(coop) + (1-α) * ncoop
            returns[i] = (self.args.mean_ratio * coop_returns[i].mean()) \
                        + ((1 - self.args.mean_ratio) * ncoop_returns[i])

        # 优势函数：A(s_t, a_t) = R_t - V(s_t)
        # values.data：使用 .data 访问数值，不追踪梯度（优势只作为权重，不参与求导）
        for i in reversed(range(rewards.size(0))):
            advantages[i] = returns[i] - values.data[i]

        # 标准化优势（可选）：零均值、单位方差，减小梯度方差，稳定训练
        if self.args.normalize_rewards:
            advantages = (advantages - advantages.mean()) / advantages.std()
            
        # 整理 log 概率：每个动作头 → [(batch_size*n), num_actions_i]
        log_p_a = [action_out[i].view(-1, num_actions[i]) for i in range(dim_actions)]
        # 动作展平：[(batch_size*n), dim_actions]
        actions = actions.contiguous().view(-1, dim_actions)

        if self.args.advantages_per_action:
            # 每个动作头分别计算 log 概率，各自乘以优势（更细粒度）
            log_prob = multinomials_log_densities(actions, log_p_a)  # [(batch*n), dim_actions]
            action_loss = -advantages.view(-1).unsqueeze(-1) * log_prob
            action_loss *= alive_masks.unsqueeze(-1)   # 屏蔽死亡智能体
        else:
            # 所有动作头联合 log 概率：L_actor = -A(s,a) * log π(a|s)
            log_prob = multinomials_log_density(actions, log_p_a)    # [(batch*n), 1]
            action_loss = -advantages.view(-1) * log_prob.squeeze()
            action_loss *= alive_masks   # 屏蔽死亡智能体

        action_loss = action_loss.sum()
        stat['action_loss'] = action_loss.item()

        # Critic 损失：L_critic = Σ(V(s_t) - R_t)²
        targets = returns
        value_loss = (values - targets).pow(2).view(-1)
        value_loss *= alive_masks   # 屏蔽死亡智能体
        value_loss = value_loss.sum()

        stat['value_loss'] = value_loss.item()
        # 总损失：L = L_actor + λ * L_critic
        loss = action_loss + self.args.value_coeff * value_loss

        # 熵正则化：H(π) = -Σ π(a|s) * log π(a|s)
        # 鼓励策略保持多样性，防止过早收敛到确定性策略
        entropy = 0
        for i in range(len(log_p_a)):
            entropy -= (log_p_a[i] * log_p_a[i].exp()).sum()
        stat['entropy'] = entropy.item()
        if self.args.entr > 0:
            # 最终目标：最小化 L_actor + λ*L_critic - β*H(π)
            loss -= self.args.entr * entropy

        loss.backward()   # 反向传播，计算所有参数的梯度

        return stat

    def run_batch(self, epoch):
        """
        运行若干局游戏，直到收集到足够的时间步数据（>= batch_size）。
        与 trainer.py 逻辑完全相同。
        """
        batch = []
        self.stats = dict()
        self.stats['num_episodes'] = 0

        while len(batch) < self.args.batch_size:
            # 还差 ≤ max_steps 步就够了，标记下一局是最后一局（控制可视化）
            if self.args.batch_size - len(batch) <= self.args.max_steps:
                self.last_step = True
            episode, episode_stat = self.get_episode(epoch)
            merge_stat(episode_stat, self.stats)   # 累加本局统计
            self.stats['num_episodes'] += 1
            batch += episode

        self.last_step = False
        self.stats['num_steps'] = len(batch)
        # 将 Transition 列表转置：[T_0, T_1, ...] → Transition([s0,s1,...], [a0,a1,...], ...)
        # 方便后续 torch.cat 等批量操作
        batch = Transition(*zip(*batch))
        return batch, self.stats

    def train_batch(self, epoch):
        """
        一次完整的训练步骤：收集数据 → 计算梯度 → 更新参数 → 衰减学习率。

        与 trainer.py区别
        末尾调用了 self.scheduler.step()，trainer.py 中未调用。
        原因：SMAC 训练周期更长，需要显式学习率衰减（每次 train_batch 后 lr *= 0.997）。
        """
        batch, stat = self.run_batch(epoch)  # 收集 batch
        self.optimizer.zero_grad()            # 清零梯度（必须，否则梯度会累积）

        s = self.compute_grad(batch)          # 计算损失并反向传播
        merge_stat(s, stat)

        # 注释掉的调试代码：打印各参数梯度（调试梯度消失/爆炸时使用）
#         for name, param in self.policy_net.named_parameters():
#             print(name)
#             print(param.grad)

        # 手动梯度归一化：compute_grad 用 sum 计算损失，这里除以总步数得到平均梯度
        # 防止 batch 越大梯度越大导致学习率隐式变化
        for p in self.params:
            if p._grad is not None:
                p._grad.data /= stat['num_steps']

        self.optimizer.step()    # 用平均梯度更新参数

        # 【SMAC 专属】每次 train_batch 后衰减学习率：lr = lr * 0.997
        # trainer.py 没有这行，SMACTrainer 需要更精细的学习率控制
        self.scheduler.step()
        return stat

    def state_dict(self):
        # 返回优化器状态（学习率、动量等），用于保存检查点
        return self.optimizer.state_dict()

    def load_state_dict(self, state):
        # 从保存的状态恢复优化器（用于断点续训）
        self.optimizer.load_state_dict(state)
