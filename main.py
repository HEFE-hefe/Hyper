import sys
import time
import signal
import argparse
import os
from pathlib import Path

import numpy as np
import torch
import visdom
import data
from HyperComm import HyperComm
from utils import *
from action_utils import parse_action_args
from trainer import Trainer
from multi_processing import MultiProcessTrainer
import gym

# 运行一局并渲染（供交互调试使用）
def disp():
    x = disp_trainer.get_episode()

# Ctrl+C退出程序
def signal_handler(signal, frame):

            print('You pressed Ctrl+C! Exiting gracefully.')
            if args.display:
                env.end_display()
            sys.exit(0)

# 执行完整的训练过程
def run(num_epochs): 
        """
        训练主循环：每个 epoch 包含 epoch_size 个 batch，每个 batch 包含 batch_size 个时间步
        每个 batch 调用一次 trainer.train_batch() 进行参数更新，并收集统计数据
        每个 epoch 结束后打印统计数据，并根据 save_every 参数保存模型检查点
        """
        # 累计总 episode 数（用于日志显示）
        num_episodes = 0
        # 创建本次运行的保存目录（run1/ run2/ 等）
        if args.save:
            os.makedirs(run_dir)
        # 训练循环：迭代 num_epochs 个 epoch
        for ep in range(num_epochs):
            epoch_begin_time = time.time()
            # 本 epoch 的统计汇总
            stat = dict()
            
            for n in range(args.epoch_size):
                if n == args.epoch_size - 1 and args.display:
                    trainer.display = True
                s = trainer.train_batch(ep)
                print('batch: ', n)
                merge_stat(s, stat)
                trainer.display = False
            # 计算并打印本 epoch 的统计数据
            epoch_time = time.time() - epoch_begin_time
            # 当前 epoch 编号（从 1 开始）
            epoch = len(log['epoch'].data) + 1
            # 累计 episode 总数
            num_episodes += stat['num_episodes']

            for k, v in log.items():
                if k == 'epoch':
                    v.data.append(epoch)
                else:
                    if k in stat and v.divide_by is not None and stat[v.divide_by] > 0:
                        # 归一化：例如 reward / num_episodes = 每局平均奖励
                        stat[k] = stat[k] / stat[v.divide_by]
                    v.data.append(stat.get(k, 0))
            # NumPy 打印小数点后 2 位
            np.set_printoptions(precision=2)
            
            print('Epoch {}'.format(epoch))
            print('Episode: {}'.format(num_episodes))
            print('Reward: {}'.format(stat['reward']))
            print('Time: {:.2f}s'.format(epoch_time))
            
            if 'enemy_reward' in stat.keys():
                print('Enemy-Reward: {}'.format(stat['enemy_reward']))
            if 'add_rate' in stat.keys():
                print('Add-Rate: {:.2f}'.format(stat['add_rate']))
            if 'success' in stat.keys():
                print('Success: {:.4f}'.format(stat['success']))
            if 'steps_taken' in stat.keys():
                print('Steps-Taken: {:.2f}'.format(stat['steps_taken']))
            if 'comm_action' in stat.keys():
                print('Comm-Action: {}'.format(stat['comm_action']))
            if 'enemy_comm' in stat.keys():
                print('Enemy-Comm: {}'.format(stat['enemy_comm']))
            # 向 Visdom 发送折线图数据
            if args.plot:
                for k, v in log.items():
                    if v.plot and len(v.data) > 0:
                        vis.line(np.asarray(v.data), np.asarray(log[v.x_axis].data[-len(v.data):]),
                        win=k, opts=dict(xlabel=v.x_axis, ylabel=k))
            # 定期保存检查点
            if args.save_every and ep and args.save and (ep+1) % args.save_every == 0:
                save(final=False, epoch=ep+1)
            # 每个 epoch 结束都覆盖保存最终模型（model.pt）
            if args.save:
                save(final=True)
    # 定义保存模型的函数，final=True 表示保存为最终模型（model.pt），否则保存为 epoch 特定的检查点（model_epN.pt）

def save(final, epoch=0): 
        d = dict()
        d['policy_net'] = policy_net.state_dict()
        d['log'] = log
        d['trainer'] = trainer.state_dict()
        if final:
            torch.save(d, run_dir / 'model.pt')
        else:
            torch.save(d, run_dir / ('model_ep%i.pt' %(epoch)))
    # 定义加载模型的函数，从指定路径加载模型参数、日志数据和训练器状态

def load(path):
        d = torch.load(path)
        # log.clear()
        policy_net.load_state_dict(d['policy_net'])
        log.update(d['log'])
        trainer.load_state_dict(d['trainer'])
    # 关闭环境显示并终止所有进程

if __name__ == '__main__':

    gym.logger.set_level(40)
    # 启用广播兼容性警告：当张量维度不匹配时会发出 UserWarning
    torch.utils.backcompat.broadcast_warning.enabled = True
    # 启用 keepdim 兼容性警告：当使用 keepdim 参数时会发出 UserWarning
    torch.utils.backcompat.keepdim_warning.enabled = True
    # 设置默认张量类型为双精度浮点数（torch.DoubleTensor），以提高数值稳定性
    torch.set_default_tensor_type('torch.DoubleTensor')
    # 多进程启动方式设为 'spawn'（而非默认的 'fork'）
    torch.multiprocessing.set_start_method('spawn', force=True)
    
    # torch.set_default_tensor_type('torch.DoubleTensor')


    parser = argparse.ArgumentParser(description='HyperComm: Multi agent communication on Hypergraph')

    # training
    # 总训练 epoch 数（默认 100）
    parser.add_argument('--num_epochs', default=100, type=int,
                        help='number of training epochs')
    # 每个 epoch 内的参数更新次数（默认 10）
    parser.add_argument('--epoch_size', type=int, default=10,
                        help='number of update iterations in an epoch') # 每次更新对应一次 train_batch 调用
    # 每次参数更新所用的时间步数（默认 500）
    parser.add_argument('--batch_size', type=int, default=500,
                        help='number of steps before each update (per thread)')
    # 并行进程数（默认 16）
    parser.add_argument('--nprocesses', type=int, default=16,
                        help='How many processes to run')
    
    # gpu
    parser.add_argument('--gpu', type=int, default=0)

    

    # model
    # LSTM 隐状态维度 / 大部分中间层的宽度（默认 64）
    parser.add_argument('--hid_size', default=64, type=int,
                        help='hidden layer size')
    # 超图编码器中 Query/Key 的投影维度（默认 128）
    # 用于 HyperGraph.wq / HyperGraph.wk
    parser.add_argument('--qk_hid_size', default=128, type=int,
                    help='query and key size')
    # 通信图是否有向（默认无向）
    parser.add_argument('--directed', action='store_true', default=False,
                        help='whether the communication graph is directed')
    # 第一个 GAT 层的自环类型
    parser.add_argument('--self_loop_type1', default=2, type=int,
                        help='self loop type in the first gat layer (0: no self loop, 1: with self loop, 2: decided by hard attn mechanism)')
    # 第二个 GAT 层的自环类型（同上）
    parser.add_argument('--self_loop_type2', default=2, type=int,
                        help='self loop type in the second gat layer (0: no self loop, 1: with self loop, 2: decided by hard attn mechanism)')
    # 非输出层 GAT 的注意力头数（默认 1）
    parser.add_argument('--gat_num_heads', default=1, type=int,
                        help='number of heads in gat layers except the last one')
    # 输出 GAT 层的注意力头数（默认 1）
    parser.add_argument('--gat_num_heads_out', default=1, type=int,
                        help='number of heads in output gat layer')
    # GAT 每个头的隐藏维度（默认 64）
    parser.add_argument('--gat_hid_size', default=64, type=int,
                        help='hidden size of one head in gat')
    # GAT 编码器的注意力头数（默认 4）（use_gat_encoder=True 时使用）在超图生成前做特征提取
    parser.add_argument('--ge_num_heads', default=4, type=int,
                        help='number of heads in the gat encoder')
    # 是否归一化第一个 GAT 层的注意力系数（默认否）
    parser.add_argument('--first_gat_normalize', action='store_true', default=False,
                        help='whether normalize the coefficients in the first gat layer of the message processor')
    # 是否归一化第二个 GAT 层的注意力系数
    
    parser.add_argument('--second_gat_normalize', action='store_true', default=False,
                        help='whether normilize the coefficients in the second gat layer of the message proccessor')
    # 是否归一化 GAT 编码器的注意力系数
    parser.add_argument('--gat_encoder_normalize', action='store_true', default=False,
                        help='whether normilize the coefficients in the gat encoder (they have been normalized if the input graph is complete)')
    # 是否在学习第一张通信图前使用 GAT 编码器
    parser.add_argument('--use_gat_encoder', action='store_true', default=False,
                        help='whether use the gat encoder before learning the first graph')
    # GAT 编码器输出维度（默认 64）
    parser.add_argument('--gat_encoder_out_size', default=64, type=int,
                        help='hidden size of output of the gat encoder')
    # 第一轮通信是否用全连接图（完全图），不学习图结构
    parser.add_argument('--first_graph_complete', action='store_true', default=False,
                        help='whether the first communication graph is set to a complete graph')
    # 第二轮通信是否用全连接图
    parser.add_argument('--second_graph_complete', action='store_true', default=False,
                        help='whether the second communication graph is set to a complete graph')
    # 第二轮通信时是否学习新的通信图结构
    parser.add_argument('--learn_second_graph', action='store_true', default=False,
                        help='whether learn a new communication graph at the second round of communication')
    # 是否对通信消息编码（压缩后传输，类似信源编码）
    parser.add_argument('--message_encoder', action='store_true', default=False,
                        help='whether use the message encoder')
    # 是否对收到的消息解码（与 message_encoder 配对使用）
    parser.add_argument('--message_decoder', action='store_true', default=False,
                        help='whether use the message decoder')
    # 智能体数量 N（默认 1，实际使用时通过 --nagents 5 等指定）
    parser.add_argument('--nagents', type=int, default=1,
                        help="number of agents")
    # 合作程度（0~1，默认 0）
    parser.add_argument('--mean_ratio', default=0, type=float,
                        help='how much coooperative to do? 1.0 means fully cooperative')
    # TBPTT 截断间隔（默认 10000，即实际上不截断）
    parser.add_argument('--detach_gap', default=10000, type=int,
                        help='detach hidden state and cell state for rnns at this interval')
    # 通信权重初始化方式（uniform 均匀分布 / zeros 全零）
    parser.add_argument('--comm_init', default='uniform', type=str,
                        help='how to initialise comm weights [uniform|zeros]')
    # 是否为每个动作头分别乘以优势（更细粒度的策略梯度）
    parser.add_argument('--advantages_per_action', default=False, action='store_true',
                        help='whether to multipy log porb for each chosen action with advantages')
    # 是否屏蔽所有通信（消融实验：测试无通信基线）
    parser.add_argument('--comm_mask_zero', action='store_true', default=False,
                        help="whether block the communication")

    # optimization
    # 折扣因子 γ（默认 1.0，即无折扣 → 等价于 MC 回报）
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='discount factor')
    # 随机种子（-1 表示自动随机生成）
    parser.add_argument('--seed', type=int, default=-1,
                        help='random seed') 
    # 是否对每个 batch 内的优势函数做标准化（零均值，单位方差）
    parser.add_argument('--normalize_rewards', action='store_true', default=False,
                        help='normalize rewards in each batch')
    # 学习率（默认 0.001），传给 RMSprop 优化器
    parser.add_argument('--lrate', type=float, default=0.001,
                        help='learning rate')
    # 熵正则化系数 β（默认 0，即不使用）
    parser.add_argument('--entr', type=float, default=0,
                        help='entropy regularization coeff')
    # Critic（价值）损失的权重 λ（默认 0.01）
    parser.add_argument('--value_coeff', type=float, default=0.01,
                        help='coefficient for value loss term')

    # 环境名称（如 predator_prey, traffic_junction, grf），传给 data.init() 加载对应环境
    parser.add_argument('--env_name', default="grf",
                        help='name of the environment to run')
    # 每局最大步数（默认 20），超过则强制结束
    parser.add_argument('--max_steps', default=20, type=int,
                        help='force to end the game after this many steps')
     # 动作数量（字符串格式，支持多动作头如 '5,5'）
    parser.add_argument('--nactions', default='1', type=str,
                        help='the number of agent actions')
     # 动作输出缩放因子（连续动作空间时使用）
    parser.add_argument('--action_scale', default=1.0, type=float,
                        help='scale action output from model')

    # other
    # 是否启用 Visdom 实时可视化训练曲线（默认关闭）
    parser.add_argument('--plot', action='store_true', default=False,
                        help='plot training progress')
    # Visdom 的环境名称（用于区分不同实验的曲线）
    parser.add_argument('--plot_env', default='main', type=str,
                        help='plot env name')
    # Visdom 服务器端口（默认 8097）
    parser.add_argument('--plot_port', default='8097', type=str,
                        help='plot port')
    parser.add_argument('--save', action="store_true", default=False,
                        help='save the model after training')
    # 是否在训练结束后保存模型（默认不保存）
    parser.add_argument('--save', action="store_true", default=False,
                        help='save the model after training')
     # 每隔多少 epoch 保存一次检查点（0 表示不定期保存）
    parser.add_argument('--save_every', default=0, type=int,
                        help='save the model after every n_th epoch')
    # 加载模型的路径（空字符串表示不加载，从头训练）
    parser.add_argument('--load', default='', type=str,
                        help='load the model')
    # 是否可视化渲染环境（开启会大幅降低速度）
    parser.add_argument('--display', action="store_true", default=False,
                        help='display environment state')
    # 是否使用随机策略（消融实验：测试随机基线）
    parser.add_argument('--random', action='store_true', default=False,
                        help="enable random model")

    # 为特定环境添加额外参数
    init_args_for_env(parser)
    # 解析所有命令行参数，返回 Namespace 对象
    args = parser.parse_args()
    # 友方智能体 = 智能体总数（初始值）
    args.nfriendly = args.nagents
    # 如果环境有敌方智能体且启用了敌方通信,则智能体总数 = 友方智能体数量 + 敌方智能体数量
    if hasattr(args, 'enemy_comm') and args.enemy_comm:
        if hasattr(args, 'nenemies'):
            args.nagents += args.nenemies
        else:
            raise RuntimeError("Env. needs to pass argument 'nenemy'.")
    # grf = Google Research Football 环境
    if args.env_name == 'grf':
        render = args.render
        args.render = False # 初始化时强制关闭渲染（避免慢速初始化）
    # 创建环境实例
    env = data.init(args.env_name, args, False)
    # 从环境获取观测维度
    args.obs_size = env.observation_dim
    # 从环境获取动作数量
    args.num_actions = env.num_actions

    # 支持多动作头
    if not isinstance(args.num_actions, (list, tuple)): # single action case
        args.num_actions = [args.num_actions] # 统一包装为列表（支持多动作头）
    args.dim_actions = env.dim_actions # 动作头数量（多离散动作时 > 1）
    
    parse_action_args(args) 

    # 生成随机种子
    if args.seed == -1:
        args.seed = np.random.randint(0,10000)
    torch.manual_seed(args.seed)

    print(args)

    # 创建 HyperComm 策略网络（Actor-Critic）
    policy_net = HyperComm(args)
    # 打印模型结构摘要
    if not args.display:
        display_models([policy_net])

    # 所有子进程共享同一份参数，但梯度不共享
    for p in policy_net.parameters():
        p.data.share_memory_()
    # 创建一个专用于可视化的 Trainer（与训练 Trainer 独立）
    disp_trainer = Trainer(args, policy_net, data.init(args.env_name, args, False))
    
    # 打开渲染
    disp_trainer.display = True

    if args.env_name == 'grf':
        args.render = render
    
    # 多进程训练：每个子进程创建独立的 Trainer 和 env 实例
    if args.nprocesses > 1:
        trainer = MultiProcessTrainer(args, lambda: Trainer(args, policy_net, data.init(args.env_name, args)))
    else:
        trainer = Trainer(args, policy_net, data.init(args.env_name, args))

    log = dict()# 等价于 log = {}
    # epoch 序号
    log['epoch'] = LogField(list(), False, None, None)
     # 奖励：按 num_episodes 归一化（即每局平均奖励）
    log['reward'] = LogField(list(), True, 'epoch', 'num_episodes')
    # 敌方奖励（仅敌方通信模式下有值）
    log['enemy_reward'] = LogField(list(), True, 'epoch', 'num_episodes')
     # 成功率（任务成功的 episode 比例）
    log['success'] = LogField(list(), True, 'epoch', 'num_episodes')
    # 平均每局步数（越少越好，说明越快完成任务）
    log['steps_taken'] = LogField(list(), True, 'epoch', 'num_episodes')
    # Add Rate（traffic_junction 专属：车辆添加速率）
    log['add_rate'] = LogField(list(), True, 'epoch', 'num_episodes')
    # 通信动作（按 num_steps 归一化）
    log['comm_action'] = LogField(list(), True, 'epoch', 'num_steps')
     # 敌方通信动作
    log['enemy_comm'] = LogField(list(), True, 'epoch', 'num_steps')
    # Critic（价值）损失（按步数归一化）
    log['value_loss'] = LogField(list(), True, 'epoch', 'num_steps')
    # Actor（策略梯度）损失
    log['action_loss'] = LogField(list(), True, 'epoch', 'num_steps')
    # 策略熵（越大说明探索越充分）
    log['entropy'] = LogField(list(), True, 'epoch', 'num_steps')

    # 连接 Visdom 服务器
    if args.plot:
        vis = visdom.Visdom(env=args.plot_env, port=args.plot_port)
    # 模型保存路径设置：./saved/环境名称/runN（N 自动递增）
    model_dir = Path('./saved') / args.env_name 
    if args.env_name == 'grf':
        model_dir = model_dir / args.scenario
    if not model_dir.exists():
        curr_run = 'run1'
    else:
        exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in
                        model_dir.iterdir() if
                        str(folder.name).startswith('run')]
        if len(exst_run_nums) == 0:
            curr_run = 'run1'
        else:
            curr_run = 'run%i' % (max(exst_run_nums) + 1)
    run_dir = model_dir / curr_run 
    
    signal.signal(signal.SIGINT, signal_handler)
    # 如果指定了加载路径，则加载模型参数和日志数据
    if args.load != '':
        load(args.load)
    # 运行训练过程
    run(args.num_epochs)
    # 训练结束后关闭环境显示
    if args.display:
        env.end_display()
    # 训练结束后保存最终模型
    if args.save:
        save(final=True)
    # 如果是多进程训练且不是交互式环境，则退出所有进程
    if sys.flags.interactive == 0 and args.nprocesses > 1:
        trainer.quit()
        import os
        os._exit(0)
