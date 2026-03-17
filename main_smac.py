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
from trainer_smac import SMACTrainer as Trainer
from multi_processing import MultiProcessTrainer
import gym

if __name__ == '__main__':

    # 屏蔽 gym 的 INFO/DEBUG 级别日志，只保留 WARNING 及以上
    gym.logger.set_level(40)

    # 开启 PyTorch 向后兼容警告，避免隐式 broadcast / keepdim 语义差异引起错误
    torch.utils.backcompat.broadcast_warning.enabled = True
    torch.utils.backcompat.keepdim_warning.enabled = True

    # 全局使用 float64，匹配 SMAC 环境返回的 float64 观测向量
    torch.set_default_tensor_type('torch.DoubleTensor')

    # 多进程内子进程使用 spawn 模式（Windows / CUDA 环境下必须）
    torch.multiprocessing.set_start_method('spawn', force=True)


    parser = argparse.ArgumentParser(description='HyperComm: Multi agent communication on Hypergraph')

    # 训练过程控制
    parser.add_argument('--num_epochs', default=100, type=int,
                        help='number of training epochs')
    parser.add_argument('--epoch_size', type=int, default=10,
                        help='number of update iterations in an epoch')
    parser.add_argument('--batch_size', type=int, default=500,
                        help='number of steps before each update (per thread)')
    parser.add_argument('--nprocesses', type=int, default=1,
                        help='How many processes to run')
    
    # 确定运行设备
    parser.add_argument('--gpu', type=int, default=0)

    

    # 网络结构超参数
    parser.add_argument('--hid_size', default=64, type=int,
                        help='hidden layer size')
    parser.add_argument('--qk_hid_size', default=128, type=int,
                    help='query and key size')
    parser.add_argument('--directed', action='store_true', default=False,
                        help='whether the communication graph is directed')
    parser.add_argument('--self_loop_type1', default=2, type=int,
                        help='self loop type in the first gat layer (0: no self loop, 1: with self loop, 2: decided by hard attn mechanism)')
    parser.add_argument('--self_loop_type2', default=2, type=int,
                        help='self loop type in the second gat layer (0: no self loop, 1: with self loop, 2: decided by hard attn mechanism)')
    parser.add_argument('--gat_num_heads', default=1, type=int,
                        help='number of heads in gat layers except the last one')
    parser.add_argument('--gat_num_heads_out', default=1, type=int,
                        help='number of heads in output gat layer')
    parser.add_argument('--gat_hid_size', default=64, type=int,
                        help='hidden size of one head in gat')
    parser.add_argument('--ge_num_heads', default=4, type=int,
                        help='number of heads in the gat encoder')
    parser.add_argument('--first_gat_normalize', action='store_true', default=False,
                        help='whether normalize the coefficients in the first gat layer of the message processor')
    parser.add_argument('--second_gat_normalize', action='store_true', default=False,
                        help='whether normilize the coefficients in the second gat layer of the message proccessor')
    parser.add_argument('--gat_encoder_normalize', action='store_true', default=False,
                        help='whether normilize the coefficients in the gat encoder (they have been normalized if the input graph is complete)')
    parser.add_argument('--use_gat_encoder', action='store_true', default=False,
                        help='whether use the gat encoder before learning the first graph')
    parser.add_argument('--gat_encoder_out_size', default=64, type=int,
                        help='hidden size of output of the gat encoder')
    parser.add_argument('--first_graph_complete', action='store_true', default=False,
                        help='whether the first communication graph is set to a complete graph')
    parser.add_argument('--second_graph_complete', action='store_true', default=False,
                        help='whether the second communication graph is set to a complete graph')
    parser.add_argument('--learn_second_graph', action='store_true', default=False,
                        help='whether learn a new communication graph at the second round of communication')
    parser.add_argument('--message_encoder', action='store_true', default=False,
                        help='whether use the message encoder')
    parser.add_argument('--message_decoder', action='store_true', default=False,
                        help='whether use the message decoder')
    parser.add_argument('--nagents', type=int, default=1,
                        help="number of agents")
    parser.add_argument('--mean_ratio', default=0, type=float,
                        help='how much coooperative to do? 1.0 means fully cooperative')
    parser.add_argument('--detach_gap', default=10000, type=int,
                        help='detach hidden state and cell state for rnns at this interval')
    parser.add_argument('--comm_init', default='uniform', type=str,
                        help='how to initialise comm weights [uniform|zeros]')
    parser.add_argument('--advantages_per_action', default=False, action='store_true',
                        help='whether to multipy log porb for each chosen action with advantages')
    parser.add_argument('--comm_mask_zero', action='store_true', default=False,
                        help="whether block the communication")

    # 优化器超参数
    parser.add_argument('--gamma', type=float, default=1.0,
                        help='discount factor')
    parser.add_argument('--seed', type=int, default=-1,
                        help='random seed') 
    parser.add_argument('--normalize_rewards', action='store_true', default=False,
                        help='normalize rewards in each batch')
    parser.add_argument('--lrate', type=float, default=0.001,
                        help='learning rate')
    parser.add_argument('--entr', type=float, default=0,
                        help='entropy regularization coeff')
    parser.add_argument('--value_coeff', type=float, default=0.01,
                        help='coefficient for value loss term')

    # 环境相关参数
    parser.add_argument('--env_name', default="smac",
                        help='name of the environment to run')
    
    parser.add_argument('--map_name', default="8m",
                        help='smac map')
    parser.add_argument('--max_steps', default=20, type=int,
                        help='force to end the game after this many steps')
    parser.add_argument('--nactions', default='1', type=str,
                        help='the number of agent actions')
    parser.add_argument('--action_scale', default=1.0, type=float,
                        help='scale action output from model')

    # 日志、可视化、存取模型
    parser.add_argument('--plot', action='store_true', default=False,
                        help='plot training progress')
    parser.add_argument('--plot_env', default='main', type=str,
                        help='plot env name')
    parser.add_argument('--plot_port', default='8097', type=str,
                        help='plot port')
    parser.add_argument('--save', action="store_true", default=False,
                        help='save the model after training')
    parser.add_argument('--save_every', default=0, type=int,
                        help='save the model after every n_th epoch')
    parser.add_argument('--load', default='', type=str,
                        help='load the model')
    parser.add_argument('--display', action="store_true", default=False,
                        help='display environment state')
    parser.add_argument('--random', action='store_true', default=False,
                        help="enable random model")


    args = parser.parse_args()

    # 环境初始化及 args 补充

    # grf 环境需要先关闭渲染再初始化
    if args.env_name == 'grf':
        render = args.render
        args.render = False
    env = data.init(args.env_name, args, False)

    # 从环境调用中读取观测维度、动作维度、智能体数量
    args.obs_size = env.observation_dim
    args.num_actions = env.num_actions
    args.nagents = env.env_info['n_agents']

    args.nfriendly = args.nagents
    # 若开启敌方智能体通信建模，将敌方 nagents 一并纳入权重
    if hasattr(args, 'enemy_comm') and args.enemy_comm:
        if hasattr(args, 'nenemies'):
            args.nagents += args.nenemies
        else:
            raise RuntimeError("Env. needs to pass argument 'nenemy'.")

    # 将 num_actions 统一包装为列表（支持多动作头）
    if not isinstance(args.num_actions, (list, tuple)):
        args.num_actions = [args.num_actions]
    args.dim_actions = env.dim_actions

    # 根据动作字段设置 continuous 标志和 naction_heads 列表
    parse_action_args(args)

    # 若未指定随机种子，随机生成一个以确保可重现性
    if args.seed == -1:
        args.seed = np.random.randint(0, 10000)
    torch.manual_seed(args.seed)

    print(args)

   
    # 初始化策略网络
    policy_net = HyperComm(args)

    if not args.display:
        display_models([policy_net])

    # 将模型参数放入共享内存，允许多进程读取同一份权重（梯度各进程独立计算）
    for p in policy_net.parameters():
        p.data.share_memory_()

    # disp_trainer 专项用于可视化展示，与训练 trainer 分开
    disp_trainer = Trainer(args, policy_net, data.init(args.env_name, args, False))
    disp_trainer.display = True
    def disp():
        x = disp_trainer.get_episode()

    # 初始化训练器（单进程 / 多进程）
    if args.env_name == 'grf':
        args.render = render
    if args.nprocesses > 1:
        # 多进程模式：每个子进程独立采样并计算梯度，主进程汇总更新
        trainer = MultiProcessTrainer(args, lambda: Trainer(args, policy_net, data.init(args.env_name, args)))
    else:
        trainer = Trainer(args, policy_net, data.init(args.env_name, args))

    # 日志字典：记录每个 epoch 的关键指标
    # 字段含义见 utils.LogField：(data, plot, x_axis, divide_by)
    log = dict()
    log['epoch'] = LogField(list(), False, None, None)
    log['reward'] = LogField(list(), True, 'epoch', 'num_episodes')
    log['enemy_reward'] = LogField(list(), True, 'epoch', 'num_episodes')
    log['success'] = LogField(list(), True, 'epoch', 'num_episodes')       # SMAC 任务胜利率
    log['steps_taken'] = LogField(list(), True, 'epoch', 'num_episodes')   # 每局平均步数
    log['add_rate'] = LogField(list(), True, 'epoch', 'num_episodes')
    log['comm_action'] = LogField(list(), True, 'epoch', 'num_steps')      # 发起通信的比例
    log['enemy_comm'] = LogField(list(), True, 'epoch', 'num_steps')
    log['value_loss'] = LogField(list(), True, 'epoch', 'num_steps')
    log['action_loss'] = LogField(list(), True, 'epoch', 'num_steps')
    log['entropy'] = LogField(list(), True, 'epoch', 'num_steps')


    if args.plot:
        vis = visdom.Visdom(env=args.plot_env, port=args.plot_port)

    # 自动生成本次实验的运行目录（run1, run2, ...）
    model_dir = Path('./saved') / args.env_name
    if args.env_name == 'grf':
        model_dir = model_dir / args.scenario
    if not model_dir.exists():
        curr_run = 'run1'
    else:
        # 查找已有 runN 目录，取最大序号 +1 作为本次运行编号
        exst_run_nums = [int(str(folder.name).split('run')[1]) for folder in
                        model_dir.iterdir() if
                        str(folder.name).startswith('run')]
        if len(exst_run_nums) == 0:
            curr_run = 'run1'
        else:
            curr_run = 'run%i' % (max(exst_run_nums) + 1)
    run_dir = model_dir / curr_run

    def run(num_epochs):
        """
        主训练循环。

        每个 epoch 进行 epoch_size 次 train_batch，累加统计
        并打印 / 可视化 / 存储检查点。
        """
        num_episodes = 0
        if args.save:
            os.makedirs(run_dir)
        for ep in range(num_epochs):
            epoch_begin_time = time.time()
            stat = dict()
            for n in range(args.epoch_size):
                # 最后一个 batch 开启展示模式（若指定 --display）
                if n == args.epoch_size - 1 and args.display:
                    trainer.display = True
                s = trainer.train_batch(ep)
                print('batch: ', n)
                merge_stat(s, stat)
                trainer.display = False

            epoch_time = time.time() - epoch_begin_time
            epoch = len(log['epoch'].data) + 1
            num_episodes += stat['num_episodes']
            # 将本 epoch 指标写入日志，需归一化的项除以对应平均基
            for k, v in log.items():
                if k == 'epoch':
                    v.data.append(epoch)
                else:
                    if k in stat and v.divide_by is not None and stat[v.divide_by] > 0:
                        stat[k] = stat[k] / stat[v.divide_by]
                    v.data.append(stat.get(k, 0))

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

            if args.plot:
                # 将每个需绘制的字段发送到 Visdom 进行实时可视化
                for k, v in log.items():
                    if v.plot and len(v.data) > 0:
                        vis.line(np.asarray(v.data), np.asarray(log[v.x_axis].data[-len(v.data):]),
                        win=k, opts=dict(xlabel=v.x_axis, ylabel=k))

            # 定期存储中间检查点
            if args.save_every and ep and args.save and (ep+1) % args.save_every == 0:
                save(final=False, epoch=ep+1)

            if args.save:
                save(final=True)

    def save(final, epoch=0):
        """
        将策略网络、日志、trainer 状态存储到文件。

        final=True  — 存为 model.pt（训练结束或每 epoch 实时刷新）
        final=False — 存为 model_epN.pt（实验中途的定期备份）
        """
        d = dict()
        d['policy_net'] = policy_net.state_dict()
        d['log'] = log
        d['trainer'] = trainer.state_dict()
        if final:
            torch.save(d, run_dir / 'model.pt')
        else:
            torch.save(d, run_dir / ('model_ep%i.pt' % (epoch)))

    def load(path):
        """
        从指定路径加载检查点，恢复策略网络、日志和 trainer 状态。
        注意：加载后不重置 epoch 计数，可以继续训练。
        """
        d = torch.load(path)
        policy_net.load_state_dict(d['policy_net'])
        log.update(d['log'])
        trainer.load_state_dict(d['trainer'])

    def signal_handler(signal, frame):
        """Ctrl+C 信号处理函数：优雅退出并关闭环境展示。"""
        print('You pressed Ctrl+C! Exiting gracefully.')
        if args.display:
            env.end_display()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)

    # 启动训练
    if args.load != '':
        load(args.load)

    run(args.num_epochs)
    if args.display:
        env.end_display()

    if args.save:
        save(final=True)

    # 多进程模式下需要显式退出，防止子进程僵尸
    if sys.flags.interactive == 0 and args.nprocesses > 1:
        trainer.quit()
        import os
        os._exit(0)



