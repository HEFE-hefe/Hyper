
from utils import *
import torch
import torch.multiprocessing as mp



class MultiProcessWorker(mp.Process):
    """
    子进程 Worker：继承自 mp.Process，在独立进程中运行。

    职责：
        - 持有一份独立的 Trainer（含策略网络和环境）
        - 监听主进程指令，按需执行数据收集或返回梯度
        - 所有进程的模型参数共享同一块内存，梯度可直接累加

    TODO: Make environment init threadsafe（当前环境初始化不保证线程安全）
    """
    def __init__(self, id, trainer_maker, comm, seed, *args, **kwargs):
        """
        参数：
            id:            Worker 编号（0, 1, 2, ...），用于区分随机种子
            trainer_maker: 无参工厂函数，调用后返回一个新的 Trainer 实例
            comm:          mp.Pipe 远端连接，用于与主进程收发消息
            seed:          基础随机种子（实际种子 = seed + id + 1，保证每进程不同）
        """
        self.id = id
        self.seed = seed
        super(MultiProcessWorker, self).__init__()
        self.trainer = trainer_maker()   # 每个 Worker 持有独立 Trainer（含独立环境）
        self.comm = comm                 # 与主进程通信的管道端点

    def run(self):
        """
        Worker 进程主循环，在子进程中执行（调用 worker.start() 后自动运行）。

        流程：
            1. 设置与主进程不同的随机种子，确保各 Worker 探索不同轨迹
            2. 进入无限循环，等待主进程发来的指令
            3. 根据指令执行对应操作，完成后发回结果

        支持的指令：
            'quit'                  → 退出进程
            ['run_batch', epoch]    → 跑一批数据、计算梯度，发回统计信息
            'send_grads'            → 将当前所有参数的梯度发回主进程
        """
        # 每个 Worker 使用不同的种子（+id+1），保证轨迹多样性
        torch.manual_seed(self.seed + self.id + 1)
        np.random.seed(self.seed + self.id + 1)

        while True:
            task = self.comm.recv()    # 阻塞等待主进程发来指令

            # 指令格式兼容：单字符串（'quit'/'send_grads'）或列表（['run_batch', epoch]）
            if type(task) == list:
                task, epoch = task     # 解包：取出指令名和 epoch 参数

            if task == 'quit':
                # 主进程通知退出，结束子进程
                return

            elif task == 'run_batch':
                # 步骤 1：与环境交互，收集一批轨迹数据
                batch, stat = self.trainer.run_batch(epoch)
                # 步骤 2：清零梯度（防止上一次反向传播的残留梯度污染）
                self.trainer.optimizer.zero_grad()
                # 步骤 3：计算损失并反向传播，梯度存入各参数的 .grad 属性
                s = self.trainer.compute_grad(batch)
                merge_stat(s, stat)
                # 步骤 4：将统计信息（奖励、损失等）发回主进程
                # 注意：此时梯度仍保存在本进程参数中，等待主进程通过 'send_grads' 取走
                self.comm.send(stat)

            elif task == 'send_grads':
                # 收集所有有梯度的参数的 .grad.data，打包成列表发回主进程
                # 主进程用这些梯度累加到自身参数上，统一做一次 optimizer.step()
                grads = []
                for p in self.trainer.params:
                    if p._grad is not None:
                        grads.append(p._grad.data)   # 只传数值，不传计算图

                self.comm.send(grads)


class MultiProcessTrainer(object):
    """
    多进程训练协调器（主进程侧）。

    职责：
        - 创建并管理所有 Worker 子进程
        - 协调并行数据收集：向各 Worker 广播 'run_batch' 指令
        - 汇总所有进程（含自身）的梯度，归一化后统一更新参数
        - 提供与单进程 Trainer 相同的接口
    """

    def __init__(self, args, trainer_maker):
        """
        参数：
            args:          
                             args.nprocesses  → 总进程数（含主进程，Worker 数 = nprocesses - 1）
                             args.seed        → 基础随机种子
                             args.random      → 是否使用随机策略（传递给 Worker）
            trainer_maker: 无参工厂函数，每次调用返回新 Trainer 实例
        """
        self.comms = []
        self.trainer = trainer_maker()   # 主进程自身也持有一个 Trainer，参与梯度计算

        # Worker 数量 = 总进程数 - 1（主进程自己也算一个"Worker"）
        self.nworkers = args.nprocesses - 1
        for i in range(self.nworkers):
            # 创建双向管道：comm 留给主进程，comm_remote 传给 Worker
            comm, comm_remote = mp.Pipe()
            self.comms.append(comm)
            worker = MultiProcessWorker(i, trainer_maker, comm_remote, seed=args.seed)
            worker.start()   # 启动子进程，Worker.run() 开始在新进程中执行

        # 梯度指针缓存（首次调用 obtain_grad_pointers 时填充）
        self.grads = None          # 主进程自身参数的 .grad.data 指针列表
        self.worker_grads = None   # 各 Worker 返回的梯度列表（嵌套列表）
        self.is_random = args.random

    def quit(self):
        """向所有 Worker 发送退出指令，终止子进程。"""
        for comm in self.comms:
            comm.send('quit')

    def obtain_grad_pointers(self):
        """
        获取并缓存所有进程的梯度指针（只需执行一次）。

        self.grads:        主进程参数梯度的 .data 引用列表，长度 = 有梯度的参数数量
        self.worker_grads: 每个 Worker 的梯度列表，形状为 [nworkers, n_params]

        为什么只做一次？
            参数对象在训练过程中不变，其 .grad.data 的内存地址固定。
            首次填充后，后续 train_batch 中直接通过指针累加，无需重复通信。

        注意：Worker 的梯度每次 run_batch + compute_grad 后都会更新，
              worker_grads 列表中存的是当前 recv() 到的最新梯度值（非缓存旧值）。
        """
        # 只在第一次调用时填充主进程参数梯度指针
        if self.grads is None:
            self.grads = []
            for p in self.trainer.params:
                if p._grad is not None:
                    self.grads.append(p._grad.data)   # 直接存 .data 引用，后续可原地修改

        # 每次都重新从 Worker 拉取最新梯度（worker_grads 缓存的是指针容器，内容每次覆盖）
        if self.worker_grads is None:
            self.worker_grads = []
            for comm in self.comms:
                comm.send('send_grads')              # 请求 Worker 发来梯度
                self.worker_grads.append(comm.recv()) # 阻塞接收，填入列表

    def train_batch(self, epoch):
        """
        一次完整的并行训练步骤：

        时序：
            T1: 向所有 Worker 广播 'run_batch' 指令（非阻塞，Worker 开始并行工作）
            T2: 主进程自身也执行 run_batch + compute_grad（与 Worker 并行）
            T3: 依次等待所有 Worker 完成并收回统计信息（同步点）
            T4: 向所有 Worker 请求梯度，汇总到主进程参数上
            T5: 归一化梯度（除以总步数），执行 optimizer.step() 更新参数

        梯度归一化：
            各进程的 compute_grad 用 sum 计算损失（非 mean）。
            汇总后除以所有进程的总步数，等效于对整个大 batch 取平均梯度。

        参数：
            epoch: 当前训练 epoch 数，透传给 Trainer.run_batch()

        返回：
            stat: 合并后的统计字典（总奖励、总步数、各损失等）
        """
        # ── 阶段 1：并行启动所有 Worker ─────────────────────────────
        # 向每个 Worker 发送 ['run_batch', epoch] 指令
        # send() 不阻塞，Worker 收到后开始在各自进程中独立执行
        for comm in self.comms:
            comm.send(['run_batch', epoch])

        # ── 阶段 2：主进程自身执行 run_batch（与 Worker 并行）────────
        batch, stat = self.trainer.run_batch(epoch)
        self.trainer.optimizer.zero_grad()           # 清零主进程梯度
        s = self.trainer.compute_grad(batch)         # 反向传播，填充 .grad
        merge_stat(s, stat)                          # 合并主进程统计

        # ── 阶段 3：收回所有 Worker 的统计信息（同步点）──────────────
        # recv() 阻塞，直到对应 Worker 完成 run_batch + compute_grad
        for comm in self.comms:
            s = comm.recv()
            merge_stat(s, stat)   # 累加各 Worker 的奖励、步数等统计

        # ── 阶段 4：汇总梯度 ─────────────────────────────────────────
        # obtain_grad_pointers 请求各 Worker 发来梯度，并缓存主进程梯度指针
        self.obtain_grad_pointers()

        # 逐参数将所有 Worker 的梯度累加到主进程参数的 .grad 上
        # self.grads[i]       : 主进程第 i 个参数的梯度（已由 compute_grad 填充）
        # self.worker_grads[w][i]: Worker w 第 i 个参数的梯度
        for i in range(len(self.grads)):
            for g in self.worker_grads:
                self.grads[i] += g[i]          # 原地累加 Worker 梯度到主进程参数
            # 除以总步数：将 sum-loss 梯度转为 mean-loss 梯度，消除 batch 大小影响
            self.grads[i] /= stat['num_steps']

        # ── 阶段 5：用归一化后的梯度更新主进程（共享）参数 ───────────
        self.trainer.optimizer.step()
        return stat

    def state_dict(self):
        """返回主进程优化器状态字典（学习率、动量等），用于保存检查点。"""
        return self.trainer.state_dict()

    def load_state_dict(self, state):
        """从检查点恢复主进程优化器状态。"""
        self.trainer.load_state_dict(state)
