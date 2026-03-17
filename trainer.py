from collections import namedtuple
from inspect import getargspec
import numpy as np
import torch
from torch import optim
import torch.nn as nn
from utils import *
from action_utils import *
import itertools
from torch.optim.lr_scheduler import StepLR

Transition = namedtuple('Transition', ('state', 'action', 'action_out', 'value', 'episode_mask', 'episode_mini_mask', 'next_state', 'reward', 'misc'))
# 每个 Transition 代表一个时间步的所有数据 = namedtuple('Transition', ('state', 'action', 'action_out', 'value', 'episode_mask', 'episode_mini_mask', 'next_state', 'reward', 'misc', 'entropy_loss'))

class Trainer(object):
    def __init__(self, args, policy_net, env):
        self.args = args # 保存超参数
        self.policy_net = policy_net # 保存策略网络（Actor-Critic）
        self.env = env # 保存环境对象

        self.display = False # 是否可视化渲染（调试用，默认关闭）
        self.last_step = False  # 是否是当前 batch 的最后一步（用于控制可视化）

        # RMSprop 优化器
        self.optimizer = optim.RMSprop(policy_net.parameters(),
            lr = args.lrate, alpha=0.97, eps=1e-6)
        #保存所有参数的列表引用
        self.params = [p for p in self.policy_net.parameters()]
        # 学习率调度：每个 epoch 后，lr = lr * 0.99（指数衰减）
        self.scheduler = StepLR(self.optimizer, step_size=1, gamma=0.99)
        # 设备选择
        self.device = torch.device('cuda', index=args.gpu) if args.gpu >= 0 and torch.cuda.is_available() else torch.device('cpu')

    def get_episode(self, epoch):
        """"
        跑一局游戏

        输入：
            epoch: 当前训练的 epoch 数，用于环境重置时传递（如果环境支持）
        
        输出：
            episode: 包含 Transition 的列表，代表一个 episode 的所有时间步数据
            stat: 包含 episode 统计信息的字典，如总奖励、步骤数等
        """
        episode = []
        # 用函数内省检查 env.reset() 的参数列表
        reset_args = getargspec(self.env.reset).args
        # 如果 reset() 支持 epoch 参数
        if 'epoch' in reset_args:
            state = self.env.reset(epoch)
        else:
            state = self.env.reset()
        
        state = state.to(self.device) # 将观测张量移到目标设备（CPU/GPU）

        # 只有在 display=True 且是最后一步时才渲染
        should_display = self.display and self.last_step 
        if should_display:
            self.env.display()
        
        stat = dict() # 统计字典，记录总奖励、步骤数等
        info = dict() # 环境额外信息字典（alive_mask 等）
        switch_t = -1 # 未使用的变量（历史遗留）

        # 初始化 LSTM 隐状态为全零
        prev_hid = torch.zeros(1, self.args.nagents, self.args.hid_size, device=self.device)
        
        for t in range(self.args.max_steps):
            # misc 存储杂项信息，dict() 为清空
            misc = dict()
            # 只在第 1 步初始化 LSTM 状态
            if t == 0:
                prev_hid = self.policy_net.init_hidden(batch_size=state.shape[0])
            # 构造策略网络的输入列表
            x = [state, prev_hid]
            # 策略网络前向传播
            action_out, value, prev_hid = self.policy_net(x, info)
            # 每隔 detach_gap 步，截断梯度传播
            if (t + 1) % self.args.detach_gap == 0:
                prev_hid = (prev_hid[0].detach(), prev_hid[1].detach())

            # 根据动作分布 action_out 采样具体动作 action
            action = select_action(self.args, action_out)
            # 将抽象动作索引 action 转换为环境可接受的格式 actual
            action, actual = translate_action(self.args, self.env, action)
            # 执行动作，环境返回
              #   next_state: 下一状态观测
              #   reward: 奖励（[n_agents] 数组）
              #   done: 是否结束（bool）
              #   info: 附加信息字典（alive_mask, is_completed 等）
            next_state, reward, done, info = self.env.step(actual)

            # 从环境获取存活掩码（1=存活 / 0=已死亡/完成）
            if 'alive_mask' in info:
                misc['alive_mask'] = info['alive_mask'].reshape(reward.shape)
            else:
                misc['alive_mask'] = np.ones_like(reward)
            
            # if smac env, reward is a dict, change it to array
            # 累积友方智能体的奖励到统计字典
            stat['reward'] = stat.get('reward', 0) + reward[:self.args.nfriendly]
            # 如果启用了敌方通信，也统计敌方奖励
            if hasattr(self.args, 'enemy_comm') and self.args.enemy_comm:
                stat['enemy_reward'] = stat.get('enemy_reward', 0) + reward[self.args.nfriendly:]

            # 两种结束条件：1环境返回 done=True（任务成功/失败） 2达到最大步骤数
            done = done or t == self.args.max_steps - 1

            episode_mask = np.ones(reward.shape)
            episode_mini_mask = np.ones(reward.shape)

            if done:
                episode_mask = np.zeros(reward.shape) # 回合结束：掩码置 0
            else:
                if 'is_completed' in info:
                    episode_mini_mask = 1 - info['is_completed'].reshape(-1) # is_completed=1 表示该智能体已完成子任务

            if should_display:
                self.env.display()
            # 打包当前时间步所有数据为 Transition 命名元组
            trans = Transition(state, action, action_out, value, episode_mask, episode_mini_mask, next_state, reward, misc)
            # 加入本局轨迹列表
            episode.append(trans)
            # 推进到下一时间步
            state = next_state
            # 游戏结束，退出循环
            if done:
                break
        # 记录本局实际运行了多少步
        stat['num_steps'] = t + 1
        stat['steps_taken'] = stat['num_steps']
        # 某些环境在整局结束后还有额外的"终局奖励"
        if hasattr(self.env, 'reward_terminal'):
            reward = self.env.reward_terminal()
            # 将终局奖励加到最后一步的奖励上
            episode[-1] = episode[-1]._replace(reward = episode[-1].reward + reward)
            # episode[-1] 的奖励更新了，stat 里的累计奖励也要同步加进去，保证统计数据一致。
            stat['reward'] = stat.get('reward', 0) + reward[:self.args.nfriendly]
            if hasattr(self.args, 'enemy_comm') and self.args.enemy_comm:
                stat['enemy_reward'] = stat.get('enemy_reward', 0) + reward[self.args.nfriendly:]

        # 如果环境提供额外统计信息（如成功率），合并到 stat 字典
        if hasattr(self.env, 'get_stat'):
            merge_stat(self.env.get_stat(), stat)
        return (episode, stat)

    def compute_grad(self, batch):
        """
        计算损失，反向传播

        输入：
            batch: 包含 Transition 的批次数据，代表多个 episode 的时间步数据
        
        输出：
            stat: 包含损失值和其他统计信息的字典，如动作损失、值函数损失、熵等
        """
        stat = dict()
        # num_actions: number of discrete actions in the action space
        num_actions = self.args.num_actions # 每个动作头的离散动作数
        # dim_actions: number of action heads
        dim_actions = self.args.dim_actions # 动作头数量（e.g., 1）

        n = self.args.nagents # 智能体数量
        batch_size = len(batch.state) # batch 中的时间步总数

        # 奖励张量: [batch_size, n]
        rewards = torch.tensor(batch.reward, device=self.device) 
        # 回合掩码: [batch_size, n]
        episode_masks = torch.tensor(batch.episode_mask, device=self.device)
        # 子任务掩码: [batch_size, n]
        episode_mini_masks = torch.tensor(batch.episode_mini_mask, device=self.device)
        
        # 动作重塑: [batch_size, n, dim_actions]
        actions = torch.tensor(batch.action, device=self.device)
        actions = actions.transpose(1, 2).view(-1, n, dim_actions)

        # 拼接所有时间步的价值估计: [batch_size, n, 1]
        values = torch.cat(batch.value, dim=0)
        # 按动作头分组
        action_out = list(zip(*batch.action_out))
        # 拼接所有时间步
        action_out = [torch.cat(a, dim=0) for a in action_out]

        # alive_masks: [batch_size * n]
        alive_masks = torch.tensor(np.concatenate([item['alive_mask'] for item in batch.misc]), device=self.device).view(-1)

        # 协作回报：所有智能体共享同一均值奖励
        coop_returns = torch.empty(batch_size, n, device=self.device)
        # 非协作回报：每个智能体只看自己的奖励
        ncoop_returns = torch.empty(batch_size, n, device=self.device)
        # 最终加权混合回报
        returns = torch.empty(batch_size, n, device=self.device)
        # 未使用（历史遗留），用于 GAE（广义优势估计）推导
        # deltas = torch.empty(batch_size, n, device=self.device)
        # 优势函数: A(s,a) = R(s,a) - V(s)
        advantages = torch.empty(batch_size, n, device=self.device)
        # 重塑: [batch_size, n]
        values = values.view(batch_size, n)

        # 初始化"下一时刻"的回报为 0（episode 结束后没有未来奖励）
        prev_coop_return = 0
        prev_ncoop_return = 0
        prev_value = 0
        prev_advantage = 0

        # 从最后一步向前遍历（倒序计算折扣回报）
        for i in reversed(range(rewards.size(0))):
            # 协作回报（共享奖励）：每个智能体看到所有人的奖励
            coop_returns[i] = rewards[i] + self.args.gamma * prev_coop_return * episode_masks[i]
            # 非协作回报（个体奖励）：额外乘以 episode_mini_mask
            ncoop_returns[i] = rewards[i] + self.args.gamma * prev_ncoop_return * episode_masks[i] * episode_mini_masks[i]

            # .clone() 防止 in-place 操作影响计算图
            prev_coop_return = coop_returns[i].clone()
            prev_ncoop_return = ncoop_returns[i].clone()

            # 混合回报：协作 + 非协作的加权混合
            returns[i] = (self.args.mean_ratio * coop_returns[i].mean()) \
                        + ((1 - self.args.mean_ratio) * ncoop_returns[i])


        for i in reversed(range(rewards.size(0))):
            # 优势函数：A(s_t, a_t) = R_t - V(s_t)
            advantages[i] = returns[i] - values.data[i]

        # 标准化优势：零均值、单位方差
        if self.args.normalize_rewards:
            advantages = (advantages - advantages.mean()) / advantages.std()
        
        # 把每个动作头的输出展平成二维：每个动作头 -> [(batch_size*n), num_actions_i]
        log_p_a = [action_out[i].view(-1, num_actions[i]) for i in range(dim_actions)]
        # 动作展平: [(batch_size*n), dim_actions]
        actions = actions.contiguous().view(-1, dim_actions)
        
        # 每个动作头独立
        if self.args.advantages_per_action:
            # 每个动作头分别计算 log 概率: [(batch_size*n), dim_actions]
            log_prob = multinomials_log_densities(actions, log_p_a)
            # 每个动作头的损失 = -A * log π(a|s)
            action_loss = -advantages.view(-1).unsqueeze(-1) * log_prob
            # 用 alive_mask 屏蔽已死亡智能体的损失
            action_loss *= alive_masks.unsqueeze(-1)
        # 联合概率
        else:
            # 所有动作头的联合 log 概率: [(batch_size*n), 1]
            log_prob = multinomials_log_density(actions, log_p_a)
            # 策略梯度损失 = -A(s,a) * log π(a|s)
            action_loss = -advantages.view(-1) * log_prob.squeeze()
            # 屏蔽死亡智能体
            action_loss *= alive_masks
            
        # 将损失求和得到标量
        action_loss = action_loss.sum()
        # 记录动作损失到统计字典
        stat['action_loss'] = action_loss.item()

        # value loss term
        # 目标价值 = 折扣回报
        targets = returns
        value_loss = (values - targets).pow(2).view(-1) # 均方误差：价值估计与实际回报的差距
        value_loss *= alive_masks # 屏蔽死亡智能体
        value_loss = value_loss.sum()
        stat['value_loss'] = value_loss.item()
        # 总损失：Actor 损失 + λ * Critic 损失
        loss = action_loss + self.args.value_coeff * value_loss

        # 熵正则化
        entropy = 0
        # 熵：H(π) = -Σ π(a|s) * log π(a|s)
        for i in range(len(log_p_a)):
            entropy -= (log_p_a[i] * log_p_a[i].exp()).sum()
        stat['entropy'] = entropy.item()
        # entr是β
        if self.args.entr > 0:
            loss -= self.args.entr * entropy

        # 最终目标：最小化 loss = L_actor + λ * L_critic - β * H(π)
        loss.backward()

        return stat

    def run_batch(self, epoch):
        """
        run_batch 的任务是跑够足够多的游戏步数，收集成一个大 batch 供训练使用

        输入：
            epoch: 当前训练的 epoch 数，用于环境重置时传递（如果环境支持）

        输出：             
            batch: 包含 Transition 的批次数据，代表多个 episode 的时间步数据
            stats: 包含 batch 统计信息的字典，如总奖励、步骤数等
        """
        # 存储所有时间步的 Transition
        batch = []
        self.stats = dict()
        self.stats['num_episodes'] = 0
        # 循环直到 batch 达到目标大小
        while len(batch) < self.args.batch_size:
            # 只在最后一局才可能渲染
            if self.args.batch_size - len(batch) <= self.args.max_steps:
                self.last_step = True
            # 跑完一局，得到轨迹和统计信息
            episode, episode_stat = self.get_episode(epoch) # 累加统计信息
            merge_stat(episode_stat, self.stats) # 计数已跑局数
            self.stats['num_episodes'] += 1 # 合并到大 batch
            batch += episode
        # 重置标志
        self.last_step = False
        # 记录总步数
        self.stats['num_steps'] = len(batch)
        # 关键操作：将 Transition 列表转置为 Transition of lists
        batch = Transition(*zip(*batch))
        return batch, self.stats

    def train_batch(self, epoch):
        """
        一次完整的训练步骤：收集数据 → 计算梯度 → 更新参数
        
        输入：
            epoch: 当前训练的 epoch 数，用于环境重置时传递（如果环境支持）
        
        输出：
            stat: 包含损失值和其他统计信息的字典，如动作损失、值函数损失、熵等
        """
        batch, stat = self.run_batch(epoch)
        # 清零所有参数的梯度
        self.optimizer.zero_grad()
        # 计算损失并反向传播
        s = self.compute_grad(batch)
        # 合并损失统计信息
        merge_stat(s, stat)
#         for name, param in self.policy_net.named_parameters():
#             print(name)
#             print(param.grad)
         # 手动梯度归一化：将梯度除以总步数
        for p in self.params:
            if p._grad is not None:
                p._grad.data /= stat['num_steps']
        # 用平均梯度更新参数
        self.optimizer.step()

        return stat

    def state_dict(self):
        """
        返回优化器的状态字典，包含当前的学习率、动量等信息，用于保存和加载模型状态
        """
        return self.optimizer.state_dict()

    def load_state_dict(self, state):
        """
        加载优化器的状态字典，恢复之前保存的学习率、动量等信息，用于继续训练或评估模型
        """
        self.optimizer.load_state_dict(state)
