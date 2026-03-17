import time
import numpy as np
import torch
from gym.spaces import Discrete
from inspect import getargspec
from smac.env import MultiAgentEnv, StarCraft2Env


class GymWrapper(object):
    """
    通用多智能体环境封装器，适用于 Gym 系列环境（如 Traffic Junction、Predator Prey、GRF）。

    
    统一观测格式：将环境返回的 numpy/tuple 观测转为 torch.Tensor [1, n, obs_size]
    统一动作接口：处理 Discrete / MultiDiscrete 两种动作空间
    屏蔽各环境的接口差异，让训练代码只需对接一套标准接口
    """
    def __init__(self, env, args):
        self.env = env
        # 根据 args.gpu 决定张量存放在 GPU 还是 CPU
        self.device = torch.device('cuda', index=args.gpu) if args.gpu >= 0 and torch.cuda.is_available() else torch.device('cpu')

    @property
    def observation_dim(self):
        """
        返回单个智能体的观测维度。

        支持两种观测空间：
          - Tuple space（多类型观测拼接）：遍历所有子空间，累加各维度
          - 普通 Box space：直接返回 np.prod(shape)
        """
        # Tuple 观测空间：每个子空间单独计算维度后累加
        if hasattr(self.env.observation_space, 'spaces'):
            total_obs_dim = 0
            for space in self.env.observation_space.spaces:
                if hasattr(self.env.action_space, 'shape'):
                    total_obs_dim += int(np.prod(space.shape))
                else: # Discrete 动作空间对应观测维度为 1
                    total_obs_dim += 1
            return total_obs_dim
        else:
            # 普通 Box 空间：将多维形状展平为一维长度
            return int(np.prod(self.env.observation_space.shape))

    @property
    def num_actions(self):
        """
        返回单个动作头的动作数量（离散动作空间的类别数）。

        - MultiDiscrete：取第一个子空间的大小（各智能体动作空间相同）
        - Discrete：直接取 n
        """
        if hasattr(self.env.action_space, 'nvec'):
            # MultiDiscrete 空间（如 Predator Prey）：nvec[0] 为第一个子动作的类别数
            return int(self.env.action_space.nvec[0])
        elif hasattr(self.env.action_space, 'n'):
            # Discrete 空间（如 Traffic Junction、GRF）
            return self.env.action_space.n

    @property
    def dim_actions(self):
        """
        返回每个智能体在每步需要输出的动作维数（动作头数量）。

        - MultiDiscrete（如 pp）：动作空间形状的第一维，即子动作数量
        - Discrete（如 tj、grf）：只有 1 个动作头
        """
        if hasattr(self.env.action_space, 'nvec'):
            # MultiDiscrete：每个智能体同时输出多个离散动作
            return self.env.action_space.shape[0]
        elif hasattr(self.env.action_space, 'n'):
            # Discrete：每步只输出 1 个动作
            return 1

    @property
    def action_space(self):
        """直接透传底层环境的动作空间对象。"""
        return self.env.action_space

    def reset(self, epoch):
        """
        重置环境，返回初始观测张量。

        部分环境（如 Traffic Junction）的 reset() 接受 epoch 参数
        用于调整难度；通过 getargspec 检查签名，动态决定是否传入。
        """
        reset_args = getargspec(self.env.reset).args
        if 'epoch' in reset_args:
            obs = self.env.reset(epoch)
        else:
            obs = self.env.reset()

        obs = self._flatten_obs(obs)
        return obs
    
    def display(self):
        """渲染当前帧画面，并暂停 0.5s 以便人眼观察。"""
        self.env.render()
        time.sleep(0.5)

    def end_display(self):
        """退出渲染模式，释放渲染资源。"""
        self.env.exit_render()

    def step(self, action):
        """
        执行一步动作，返回 (观测, 奖励, 是否结束, 附加信息)。

        当 dim_actions==1 时（Discrete 空间），将动作从列表中取出，
        以匹配底层环境期望的标量/一维格式。
        """
        # TODO: 将所有环境统一改为接受动作列表，去掉此处的特殊处理
        if self.dim_actions == 1:
            action = action[0]
        obs, r, done, info = self.env.step(action)
        obs = self._flatten_obs(obs)
        return (obs, r, done, info)

    def reward_terminal(self):
        """
        返回 episode 结束时的额外奖励（部分环境支持）。
        不支持该接口的环境返回全零数组。
        """
        if hasattr(self.env, 'reward_terminal'):
            return self.env.reward_terminal()
        else:
            return np.zeros(1)

    def _flatten_obs(self, obs):
        """
        将原始观测统一转为 torch.Tensor，形状 [1, n_agents, obs_size]。

        处理两种格式：
          - tuple/list：每个智能体观测为多段子观测，需逐段 flatten 后拼接
          - numpy array：直接 reshape 即可
        最后添加 batch 维（unsqueeze 操作通过 reshape 实现），并转到目标设备。
        """
        if isinstance(obs, tuple):
            _obs = []
            for agent in obs:  # 遍历每个智能体的观测（tuple/list 格式）
                ag_obs = []
                for obs_kind in agent:
                    # 将每段子观测展平为 1D
                    ag_obs.append(np.array(obs_kind).flatten())
                _obs.append(np.concatenate(ag_obs))
            obs = np.stack(_obs)

        # reshape 为 [1, n_agents, obs_size] 并转为 float64 张量
        obs = obs.reshape(1, -1, self.observation_dim)
        obs = torch.from_numpy(obs).double()
        return obs.to(self.device)

    def get_stat(self):
        """
        获取环境统计信息（如胜率、碰撞数等），用于日志记录。
        移除 'steps_taken' 键以避免与训练框架的步数统计冲突。
        不支持该接口的环境返回空字典。
        """
        if hasattr(self.env, 'stat'):
            self.env.stat.pop('steps_taken', None)
            return self.env.stat
        else:
            return dict()



class SMACWrapper(object):
    """
    StarCraft Multi-Agent Challenge（SMAC）专用封装器。

    与 GymWrapper 的主要差异：
      - 直接在内部创建 StarCraft2Env，不接受外部 env 参数
      - 通过 get_env_info() 获取观测维度和动作数，而非 observation_space
      - 动作执行时需调用 env.get_obs() 主动获取下一步观测
      - 提供 get_avail_actions()：返回每个智能体当前合法动作掩码（SMAC 特有）
    """
    def __init__(self, args):
        # 根据地图名称创建 SMAC 环境实例
        self.env = StarCraft2Env(map_name=args.map_name)
        # 缓存环境信息（obs_shape, n_actions, n_agents 等）
        self.env_info = self.env.get_env_info()
        self.device = torch.device('cuda', index=args.gpu) if args.gpu >= 0 and torch.cuda.is_available() else torch.device('cpu')

    @property
    def observation_dim(self):
        """返回单个智能体的观测维度（从 env_info 中读取）。"""
        return self.env_info.get('obs_shape')

    @property
    def num_actions(self):
        """返回每个智能体的动作类别数（含移动、攻击、停止等）。"""
        return self.env_info.get('n_actions')

    @property
    def dim_actions(self):
        """SMAC 每步每个智能体只输出 1 个离散动作，与 Discrete 场景相同。"""
        return 1  # 与 Discrete 情况相同

    @property
    def action_space(self):
        """返回 Discrete 动作空间对象，类别数为环境总动作数。"""
        return Discrete(self.env.get_total_actions())

    def reset(self):
        """重置环境，返回初始观测张量 [1, n_agents, obs_size]。"""
        obs, _ = self.env.reset()
        obs = self._flatten_obs(obs)
        return obs
    
    def step(self, action):
        """
        （已被下方重载版本覆盖，此方法实际不会被调用）
        保留仅供参考：直接传入 action 列表执行一步。
        """
        # TODO: 将所有环境统一改为接受动作列表
        if self.dim_actions == 1:
            action = action[0]
        obs, r, done, info = self.env.step(action)
        obs = self._flatten_obs(obs)
        return (obs, r, done, info)
    
    def step(self, action_dict):
        """
        执行一步动作，返回 (观测, 奖励, 是否结束, 附加信息)。

        SMAC 的特殊之处：
          - 动作通过 env.step(actions) 执行，返回 (reward, done, info)
          - 观测需要额外调用 env.get_obs() 主动获取（不像 Gym 直接从 step 返回）
          - action_dict[0] 是所有智能体动作组成的张量，list() 转为 Python 列表

        Args:
            action_dict: 动作容器，action_dict[0] 为所有智能体动作的张量/列表
        """
        # 取出所有智能体的动作，转为 Python list 以匹配 SMAC 接口
        actions = list(action_dict[0])

        reward, done, info = self.env.step(actions)
        # SMAC 不从 step 直接返回观测，需主动调用 get_obs()
        obs_list = self.env.get_obs()
        obs = self._flatten_obs(obs_list)
        return obs, reward, done, info

    # def reward_terminal(self):
    #     # if hasattr(self.env, 'reward_terminal'):
    #     #     return self.env.reward_terminal()
    #     # else:
    #     #     return np.zeros(1)
        
    #     return np.zeros(self.env_info["n_agents"])

    def _flatten_obs(self, obs):
        """
        将 SMAC 返回的观测转为 torch.Tensor，形状 [1, n_agents, obs_size]。

        SMAC 返回的观测是 list of numpy arrays（每个智能体一个）。
        支持 tuple 格式（与 GymWrapper 保持兼容），但 SMAC 通常直接返回 list。
        使用 float64 以与神经网络的 double() 精度对齐。
        """
        if isinstance(obs, tuple):
            _obs = []
            for agent in obs:  # 遍历每个智能体（tuple 格式）
                ag_obs = []
                for obs_kind in agent:
                    ag_obs.append(np.array(obs_kind).flatten())
                _obs.append(np.concatenate(ag_obs))
            obs = np.stack(_obs)
        # reshape 添加 batch 维：[n_agents, obs_size] → [1, n_agents, obs_size]
        obs = torch.tensor(obs, dtype=torch.float64, device=self.device)
        obs = obs.reshape(1, -1, self.observation_dim)
        return obs

    def get_stat(self):
        """
        获取环境统计信息，用于日志记录。
        移除 'steps_taken' 避免与训练框架步数统计冲突。
        """
        if hasattr(self.env, 'stat'):
            self.env.stat.pop('steps_taken', None)
            return self.env.stat
        else:
            return dict()
        
    def get_avail_actions(self):
        """
        获取每个智能体当前可用动作的掩码（SMAC 特有接口）。

        返回形状 [n_agents, n_actions] 的 0/1 矩阵：
          1 → 该动作当前合法（如目标在攻击范围内）
          0 → 该动作当前非法（如已死亡、目标不可见）

        在 trainer_smac.py 中用于过滤非法动作，防止智能体选择无效行为。
        """
        return self.env.get_avail_actions()
