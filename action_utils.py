import numpy as np
import torch
from torch.autograd import Variable

def parse_action_args(args):
    """
    解析动作空间配置，向 args 写入 continuous 和 naction_heads 两个字段。

    优先读取环境通过 multi_agent_init 写入的 num_actions：
      num_actions[0] > 0  — 离散动作，直接用 num_actions 列表作为各头维度。

    若 num_actions 为零，则回退到解析 --nactions 字符串（格式 'N' 或 'N1:N2:...'）：
      '1'        — 真连续动作（Gaussian）
      'N'(N>1)   — 每个动作维度均 N 离散动作
      'N1:N2:...' — 各头个性化维度
    """
    if args.num_actions[0] > 0:
        # 环境已通过 num_actions 显式指定离散动作维度
        args.continuous = False
        args.naction_heads = [int(args.num_actions[i]) for i in range(args.dim_actions)]
    else:
        # 环境未指定，回退解析 --nactions 字符串
        actions_heads = args.nactions.split(':')
        if len(actions_heads) == 1 and int(actions_heads[0]) == 1:
            args.continuous = True
        elif len(actions_heads) == 1 and int(actions_heads[0]) > 1:
            args.continuous = False
            args.naction_heads = [int(actions_heads[0]) for _ in range(args.dim_actions)]
        elif len(actions_heads) > 1:
            args.continuous = False
            args.naction_heads = [int(i) for i in actions_heads]
        else:
            raise RuntimeError("--nactions wrong format!")

def select_action(args, action_out, available_actions=None):
    """
    从策略网络输出中采样动作。

    连续动作：从高斯分布 N(μ, σ) 采样，返回 shape = (n, action_dim)。

    离散动作（无可用动作掩码）：
      对每个动作头的 log_prob 取 exp 后多项式采样，
      返回 shape = (n, num_action_heads, 1)。

    离散动作（有可用动作掩码）：
      将不可用动作对应的 log_prob 置为 -inf，
      softmax 后采样，确保不会选到非法动作。

    Args:
        action_out         (列表 of Tensor): 策略输出（log_probs 向量列表）
        available_actions  (Tensor | None):   合法动作指示向量，shape = (n, num_actions)

    Returns:
        Tensor: 采样得到的动作索引，已 detach
    """
    if args.continuous:
        action_mean, _, action_std = action_out
        action = torch.normal(action_mean, action_std)
        return action.detach()
    else:
        if available_actions is None:
            log_p_a = action_out
            p_a = [[z.exp() for z in x] for x in log_p_a]
            ret = torch.stack([torch.stack([torch.multinomial(x, 1).detach() for x in p]) for p in p_a])
            return ret
        else:
            if len(action_out) < 2:
                log_p_a = action_out[0].clone()
                # 将不可用动作的 log_prob 置为 -inf，softmax 后概率趋近 0
                log_p_a[available_actions == 0] = float('-inf')
                p_a = torch.softmax(log_p_a, dim=-1)
                ret = torch.stack([torch.multinomial(x, 1).detach() for x in p_a])
                return ret
            else:
                # 存在通信动作头（action_out[1]）时分开处理：
                # 环境动作头加掩码后 softmax，通信动作头直接取 exp
                log_p_a = action_out[0].clone()
                log_p_comm = action_out[1].clone()
                log_p_a[available_actions == 0] = float('-inf')
                p_a = [torch.softmax(log_p_a[0], dim=-1)]
                p_comm = [x.exp() for x in log_p_comm]
                p_concat = [p_a, p_comm]
                ret = torch.stack([torch.stack([torch.multinomial(x, 1).detach() for x in p]) for p in p_concat])
                return ret

def translate_action(args, env, action):
    """
    将策略输出的动作张量转换为环境可接受的 numpy 格式。

    离散动作（num_actions > 0）：
      直接将 Tensor 列表转成 numpy 数组，action == actual。

    连续动作（continuous=True）：
      将动作按比例缩放并裁剪到 [-1, 1]，再映射到环境的 [low, high] 范围。

    离散头还原连续区间（非真连续）：
      将离散索引线性映射到 [low, high]。

    Args:
        env:    环境对象，用于读取 action_space.low/high
        action: 策略输出的动作张量

    Returns:
        (action, actual): action 为网络输出的原始表示，
                          actual 为传入环境的真实动作数值
    """
    if args.num_actions[0] > 0:
        # 离散动作：直接转 numpy，action 与 actual 相同
        action = action.to('cpu')
        action = [x.squeeze().data.numpy() for x in action]
        actual = action
        return action, actual
    else:
        if args.continuous:
            action = action.data[0].numpy()
            cp_action = action.copy()
            # 将连续动作裁剪到 [-1, 1] 后线性映射到环境 [low, high]
            for i in range(len(action)):
                low = env.action_space.low[i]
                high = env.action_space.high[i]
                cp_action[i] = cp_action[i] * args.action_scale
                cp_action[i] = max(-1.0, min(cp_action[i], 1.0))
                cp_action[i] = 0.5 * (cp_action[i] + 1.0) * (high - low) + low
            return action, cp_action
        else:
            actual = np.zeros(len(action))
            for i in range(len(action)):
                low = env.action_space.low[i]
                high = env.action_space.high[i]
                actual[i] = action[i].data.squeeze()[0] * (high - low) / (args.naction_heads[i] - 1) + low
            action = [x.squeeze().data[0] for x in action]
            return action, actual
