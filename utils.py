import numbers
import math
from collections import namedtuple

import numpy as np

import torch
import torch.nn.functional as F
import time
import sys
# 日志字段描述符
# data:      该指标的历史数据列表
# plot:      是否在 TensorBoard / 日志图中绘制该指标
# x_axis:    绘图时横轴对应的字段名（如 'epoch'）
# divide_by: 计算均值时的归一化除数字段名（如 'num_steps'）
LogField = namedtuple('LogField', ('data', 'plot', 'x_axis', 'divide_by'))

def merge_stat(src, dest):
    """
    将 src 字典中的统计数据累加合并到 dest 字典。

    合并规则：
      - 键不存在：直接插入
      - 数值（int/float）：累加
      - numpy 数组（如多智能体奖励向量）：逐元素累加
      - 列表：拼接或追加
    """
    for k, v in src.items():
        if not k in dest:
            dest[k] = v
        elif isinstance(v, numbers.Number):
            dest[k] = dest.get(k, 0) + v
        elif isinstance(v, np.ndarray):
            dest[k] = dest.get(k, 0) + v
        else:
            if isinstance(dest[k], list) and isinstance(v, list):
                dest[k].extend(v)
            elif isinstance(dest[k], list):
                dest[k].append(v)
            else:
                dest[k] = [dest[k], v]

def normal_entropy(std):
    """
    计算正态分布的微分熵（连续动作策略专用）。

    公式：H = 0.5 + 0.5 · log(2π σ²)
    对 action 各维度求和后返回，shape = (batch, 1)。
    """
    var = std.pow(2)
    entropy = 0.5 + 0.5 * torch.log(2 * var * math.pi)
    return entropy.sum(1, keepdim=True)

def normal_log_density(x, mean, log_std, std):
    """
    计算正态分布的对数概率密度 log p(x | μ, σ)（连续动作策略梯度专用）。

    公式：log p = -（x-μ)²/(2σ²) - 0.5·log(2π) - log σ
    对 action 各维度求和后返回，shape = (batch, 1)。
    """
    var = std.pow(2)
    log_density = -(x - mean).pow(2) / (2 * var) - 0.5 * math.log(2 * math.pi) - log_std
    return log_density.sum(1, keepdim=True)

def multinomials_log_density(actions, log_probs):
    """
    计算多动作头离散策略的联合对数概率（用于策略梯度损失）。

    对每个动作头，从 log_probs[i] 中 gather 出实际采样动作的 log 概率，
    各头累加后得到联合对数概率，shape = (batch, 1)。
    """
    log_prob = 0
    for i in range(len(log_probs)):
        log_prob = log_prob + log_probs[i].gather(1, actions[:, i].long().unsqueeze(1))
    return log_prob

def multinomials_log_densities(actions, log_probs):
    """
    计算多动作头离散策略各头的对数概率（用于 advantages_per_action 模式）。

    与 multinomials_log_density 的区别：各头概率保持独立，
    拼接后返回，shape = (batch, num_action_dims)，
    允许对每个动作头分别加权优势函数。
    """
    log_prob = [0] * len(log_probs)
    for i in range(len(log_probs)):
        log_prob[i] = log_prob[i] + log_probs[i].gather(1, actions[:, i].long().unsqueeze(1))
    log_prob = torch.cat(log_prob, dim=-1)
    return log_prob

def get_flat_params_from(model):
    """
    将模型所有参数展平并拼接为一维张量。

    常用于 TRPO / 共轭梯度等需要将参数视为向量的优化方法。
    与 set_flat_params_to 配套使用。
    """
    params = []
    for param in model.parameters():
        params.append(param.data.view(-1))

    flat_params = torch.cat(params)
    return flat_params

def set_flat_params_to(model, flat_params):
    """
    将一维参数张量按各层原始形状写回模型。

    按 model.parameters() 的顺序依次切片并 reshape，
    与 get_flat_params_from 配套使用。
    """
    prev_ind = 0
    for param in model.parameters():
        flat_size = int(np.prod(list(param.size())))
        param.data.copy_(
            flat_params[prev_ind:prev_ind + flat_size].view(param.size()))
        prev_ind += flat_size

def get_flat_grad_from(net, grad_grad=False):
    """
    将模型所有参数的梯度展平并拼接为一维张量。

    grad_grad=False（默认）：返回一阶梯度，用于 TRPO 等方法。
    grad_grad=True：返回二阶梯度（.grad.grad），用于元学习 / MAML 等场景。
    """
    grads = []
    for param in net.parameters():
        if grad_grad:
            grads.append(param.grad.grad.view(-1))
        else:
            grads.append(param.grad.view(-1))

    flat_grad = torch.cat(grads)
    return flat_grad

class Timer:
    """
    简易计时上下文管理器。

    用法：
        with Timer("forward pass"):
            output = model(input)
        # 自动打印 "forward pass: 0.023 s"
    """
    def __init__(self, msg, sync=False):
        self.msg = msg
        self.sync = sync  # 保留字段（暂未使用，预留给 CUDA 同步计时）

    def __enter__(self):
        self.start = time.time()
        return self

    def __exit__(self, *args):
        self.end = time.time()
        self.interval = self.end - self.start
        print("{}: {} s".format(self.msg, self.interval))

def pca(X, k=2):
    """
    对输入矩阵 X 做 PCA 降维，返回投影到前 k 个主成分上的结果。

    步骤：去均值 → 转置后 SVD → 取前 k 列右奇异向量 → 投影
    常用于对智能体隐状态或通信特征做可视化降维。
    """
    X_mean = torch.mean(X, 0)
    X = X - X_mean.expand_as(X)
    U, S, V = torch.svd(torch.t(X))
    return torch.mm(X, U[:, :k])

def init_args_for_env(parser):
    """
    根据命令行中的 --env_name 参数，向 argparse parser 注入对应环境的专属参数。

    支持的环境映射：
      predator_prey      → PredatorPrey-v0
      traffic_junction   → TrafficJunction-v0
      grf                → GRFWrapper-v0
      levers             → Levers-v0
      number_pairs       → NumberPairs-v0

    实现方式：临时实例化环境，调用其 init_args(parser) 方法注入专属参数
    （如 obs_size、num_actions、nagents 等），使 main.py 的 parse_args 能正确解析。
    若 --env_name 未指定或不在映射表中，则静默跳过。
    """
    env_dict = {
        'levers': 'Levers-v0',
        'number_pairs': 'NumberPairs-v0',
        'predator_prey': 'PredatorPrey-v0',
        'traffic_junction': 'TrafficJunction-v0',
        'grf': 'GRFWrapper-v0'
    }

    # 从 sys.argv 中手动查找 --env_name 的值（parser 此时尚未完成解析）
    args = sys.argv
    env_name = None
    for index, item in enumerate(args):
        if item == '--env_name':
            env_name = args[index + 1]

    if not env_name or env_name not in env_dict:
        return

    import gym
    # 实例化环境，调用其 init_args 注入专属命令行参数定义
    env = gym.make(env_dict[env_name])
    env.init_args(parser)

def display_models(list_models):
    """
    打印所有模型的结构摘要，以分隔线包围。

    在实验开始时调用，便于在日志中记录当前使用的网络结构，
    方便事后复现和 debug。
    """
    print('=' * 100)
    print('Model log:\n')
    for model in list_models:
        print(model)
    print('=' * 100 + '\n')
