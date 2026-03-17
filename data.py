import sys
import gym
import ic3net_envs

from env_wrappers import *


def init(env_name, args, final_init=True):
    """
    根据环境名称创建并初始化对应的多智能体环境。

    流程：
      用 gym.make / SMACWrapper 实例化原始环境
      若需要终端可视化（args.display），调用 init_curses()
      调用 multi_agent_init(args) 注入智能体数量、观测维度等配置
      用 GymWrapper 统一观测格式为 [1, n, obs_size] 张量

    支持的环境：
      predator_prey      — 捕食者-猎物合作任务（PredatorPrey-v0）
      traffic_junction   — 多路口交通协同任务（TrafficJunction-v0）
      smac               — 星际争霸多智能体对战任务（SMACWrapper）

    Args:
        env_name   (str):  环境标识字符串
        args       (Namespace): 全局超参数，含 nagents、display 等字段
        final_init (bool): 保留参数，当前未使用

    Returns:
        env: 经过统一包装后的环境对象
    """
    if env_name == 'predator_prey':
        env = gym.make('PredatorPrey-v0')
        if args.display:
            env.init_curses()
        env.multi_agent_init(args)
        env = GymWrapper(env, args)
    elif env_name == 'traffic_junction':
        env = gym.make('TrafficJunction-v0')
        if args.display:
            env.init_curses()
        env.multi_agent_init(args)
        env = GymWrapper(env, args)
    elif env_name == 'smac':
        # SMACWrapper 内部已完成 StarCraft II 环境的初始化与观测格式统一
        env = SMACWrapper(args)
    else:
        raise RuntimeError("wrong env name")

    return env
