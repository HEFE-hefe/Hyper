import torch
import torch.nn.functional as F
from torch import nn
from gnn_layers import GAT, HyperGraph

class HyperComm(nn.Module):
    def __init__(self, args):
        """
        HyperComm 策略网络初始化。

        整体架构：
          观测编码器 (Linear)
            LSTM 隐状态更新
            超图编码器 (HyperGraph) 生成超图关联矩阵与通信特征
            拓扑生成器 (gumbel_softmax_mlp / GAT encoder) 学习稀疏通信图
            消息分发 (distributer GAT) 在通信图上聚合邻居消息
            动作头 / 价值头 输出策略分布与状态价值

        Args:
            args: 全局超参数命名空间，关键字段包括：
                nagents, hid_size, obs_size, naction_heads,
                gat_hid_size, gat_num_heads, self_loop_type1, first_gat_normalize,
                use_gat_encoder, gat_encoder_out_size, ge_num_heads,
                first_graph_complete, directed,
                message_encoder, message_decoder, comm_init,
                batch_size, gpu
        """
        super(HyperComm, self).__init__()
        self.args = args
        self.nagents = args.nagents
        self.hid_size = args.hid_size
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = torch.device('cuda', index=args.gpu) if args.gpu >= 0 and torch.cuda.is_available() else torch.device('cpu')
        
        dropout = 0
        negative_slope = 0.2  # LeakyReLU 负半轴斜率，GAT 内部注意力激活使用

        # 消息分发器：GAT 网络，在通信图上聚合邻居隐状态；average=False 保留多头拼接输出
        self.distributer = GAT(args.hid_size, args.gat_hid_size, dropout=dropout, negative_slope=negative_slope, num_heads=args.gat_num_heads, self_loop_type=args.self_loop_type1, average=False, normalize=args.first_gat_normalize)
        # 可选：Scheduler 的 GAT 编码器，将隐状态压缩为更低维特征后再送入拓扑生成 MLP
        if args.use_gat_encoder:
            self.comm_encoder = GAT(args.hid_size, args.gat_encoder_out_size, dropout=dropout, negative_slope=negative_slope, num_heads=args.ge_num_heads, self_loop_type=1, average=True, normalize=args.gat_encoder_normalize)
        
        # 观测编码器：将原始观测从 obs_size 映射到 hid_size
        self.obs_encoder = nn.Linear(args.obs_size, args.hid_size)

        self.init_hidden(args.batch_size)
        # LSTM 单元：输入/隐状态均为 hid_size；double() 使用 float64 精度（与观测数据类型对齐）
        self.lstm_cell= nn.LSTMCell(args.hid_size, args.hid_size).double()

        # 拓扑解码器 MLP（Scheduler）：默认 None，仅当需要学习稀疏通信图时创建
        self.gumbel_softmax_mlp = None
        if not args.first_graph_complete:
            if args.use_gat_encoder:
                # 使用 GAT 编码器压缩后的特征（维度更小），网络层数相对较少
                self.gumbel_softmax_mlp = nn.Sequential(
                    nn.Linear(args.gat_encoder_out_size*2, args.gat_encoder_out_size//2),
                    nn.ReLU(),
                    nn.Linear(args.gat_encoder_out_size//2, args.gat_encoder_out_size//2),
                    nn.ReLU(),
                    nn.Linear(args.gat_encoder_out_size//2, 2))
            else:
                # 直接用隐状态（维度较大），网络层数更多以保持表达能力
                self.gumbel_softmax_mlp = nn.Sequential(
                    nn.Linear(self.hid_size*2, self.hid_size//2),
                    nn.ReLU(),
                    nn.Linear(self.hid_size//2, self.hid_size//8),
                    nn.ReLU(),
                    nn.Linear(self.hid_size//8, 2))
                
        # 可选：消息编码器，在将隐状态发给 distributer 前进行线性变换
        if args.message_encoder:
            self.message_encoder = nn.Linear(args.hid_size, args.hid_size)
        # 可选：消息解码器，在收到聚合消息后进行线性变换
        if args.message_decoder:
            self.message_decoder = nn.Linear(args.hid_size, args.hid_size)

        # comm_init='zeros'：将通信相关权重初始化为 0，训练初期等效于无通信，避免随机初始化干扰
        if args.comm_init == 'zeros':
            if args.message_encoder:
                self.message_encoder.weight.data.zero_()
            if args.message_decoder:
                self.message_decoder.weight.data.zero_()
            if not args.first_graph_complete:
                # Module.apply() 递归地对所有子模块调用 init_linear，将 Linear 权重和偏置置零
                self.gumbel_softmax_mlp.apply(self.init_linear)

                   
        
        # 动作输出头：根据 args.naction_heads 定义多个动作头，每个头输出对应动作维度的 logit 分布
        self.action_heads = nn.ModuleList([nn.Linear(2*args.hid_size, o)
                                        for o in args.naction_heads])
        # 价值输出头：估计当前状态的价值（强化学习中 Critic 的功能）
        self.value_head = nn.Linear(2 * self.hid_size, 1)
        
        # 创建超图编码器实例
        self.Hypergraph_Encoder = HyperGraph(args)
        

        self.to(self.device)

    def forward(self, x, info={}):
        """
        前向传播：完整的一步通信与决策流程。

        Args:
            x (list): 输入列表 [observations, (hidden_state, cell_state)]
                observations (tensor): 所有智能体当前观测，形状 [batch_size=1, n, obs_size]
                hidden_state (tensor): 上一时间步 LSTM 隐状态，形状 [n, hid_size]
                cell_state  (tensor): 上一时间步 LSTM 单元状态，形状 [n, hid_size]
            info (dict): 可选附加信息，如 alive_mask（Traffic Junction 场景使用）

        Returns:
            action_out (list[tensor]): 各动作头的对数概率分布，形状 [1, n, num_actions]
            value_head (tensor): 各智能体的状态价值估计 V(s)，形状 [n, 1]
            (hidden_state, cell_state): 更新后的 LSTM 状态，各形状 [n, hid_size]
        """

        # n: 智能体数量
        obs, extras = x

        # 对观测进行线性变换：[1, n, obs_size] → [1, n, hid_size]
        encoded_obs = self.obs_encoder(obs)
        # 解包 LSTM 的上一步状态
        hidden_state, cell_state = extras

        batch_size = encoded_obs.size()[0]
        n = self.nagents

        # 获取智能体掩码：标记哪些智能体还"活着
        _, agent_mask = self.get_agent_mask(batch_size, info)

        # comm_mask_zero=True 时将 agent_mask 全置零，屏蔽所有通信（消融实验用）
        if self.args.comm_mask_zero:
            agent_mask *= torch.zeros(n, 1)

        # LSTM 隐状态更新：squeeze() 去掉 batch 维 [1,n,hid] → [n,hid]，满足 LSTMCell 输入要求
        hidden_state, cell_state = self.lstm_cell(encoded_obs.squeeze(), (hidden_state, cell_state))

        
        # 超图生成 
        # comm：    超图编码后的智能体特征，[1, n, hid_size]
        # H_matrix：超图关联矩阵 H（Incidence Matrix），[1, n, n]
        comm, H_matrix = self.Hypergraph_Encoder(obs)
        comm = comm.squeeze()      # 去掉 batch 维，否则后续形状不匹配
        H_matrix = H_matrix.squeeze()

        # Hyper_incidence = torch.matmul(H_matrix, H_matrix.t())
        # Hyper_incidence = torch.where(Hyper_incidence > 0, torch.ones_like(Hyper_incidence), torch.zeros_like(Hyper_incidence))
        
        # 屏蔽已死亡智能体发出的通信（agent_mask 中死亡智能体对应行为 0）
        comm = comm * agent_mask

        # 通信图生成
        if self.args.first_graph_complete:
            # 完全图模式：所有存活智能体两两连通，不学习拓扑
            adj = self.get_complete_graph(agent_mask)
        elif self.args.use_gat_encoder:
            # 先用完全图运行 GAT 编码器，得到压缩特征，再送入 MLP 学习稀疏拓扑
            adj_complete = self.get_complete_graph(agent_mask)
            encoded_state = self.comm_encoder(comm, adj_complete)
            adj = self.topo_generator(self.gumbel_softmax_mlp, encoded_state, agent_mask, self.args.directed)
        else:  # 默认用超图特征 comm 送入 MLP 学习拓扑
            adj = self.topo_generator(self.gumbel_softmax_mlp, comm, agent_mask, self.args.directed)

        # 消息分发：在学习到的通信图 adj 上运行 GAT
        comm = F.elu(self.distributer(comm, adj))

        # 再次屏蔽死亡智能体接收到的消息
        comm = comm * agent_mask
        
        if self.args.message_decoder:
            # 可选：对聚合消息做线性解码
            comm = self.message_decoder(comm)

        # 重塑为 [batch_size, n, hid_size] 以便动作头处理
        h = hidden_state.view(batch_size, n, self.hid_size)
        c = comm.view(batch_size, n, self.hid_size)
        # 动作头：对每个动作头计算 log_softmax，输出对数概率分布 [1, n, num_actions]
        action_out = [F.log_softmax(action_head(torch.cat((h, c), dim=-1)), dim=-1) for action_head in self.action_heads]

        # 价值头：拼接 [hidden_state, comm] → 标量 V(s)，形状 [n, 1]
        value_head = self.value_head(torch.cat((hidden_state, comm), dim=-1))

        return action_out, value_head, (hidden_state.clone(), cell_state.clone())

    def get_agent_mask(self, batch_size, info):
        """
        生成智能体掩码，用于屏蔽不活跃（已到达目标/已死亡）的智能体。

        Args:
            batch_size (int): 批大小
            info (dict): 环境附加信息，包含 'alive_mask' 键（numpy 数组，shape [n]）

        Returns:
            num_agents_alive (int): 当前存活智能体数量
            agent_mask (tensor): 形状 [n, 1]，存活为 1，死亡为 0
        """

        n = self.nagents

        if 'alive_mask' in info:
            agent_mask = torch.from_numpy(info['alive_mask'])
            num_agents_alive = agent_mask.sum()
        else:
            agent_mask = torch.ones(n)
            num_agents_alive = n

        agent_mask = agent_mask.view(n, 1).clone()
        
        agent_mask = agent_mask.to(self.device)

        return num_agents_alive, agent_mask

    def init_linear(self, m):
        """
        将 nn.Linear 层的权重和偏置初始化为 0。
        配合 Module.apply() 递归作用于子模块，用于将 gumbel_softmax_mlp 全部置零，
        使训练初期拓扑生成器输出均匀分布（无先验偏好）。
        """
        if type(m) == nn.Linear:
            m.weight.data.fill_(0.)
            m.bias.data.fill_(0.)
        
    def init_hidden(self, batch_size):
        """
        初始化 LSTM 的隐藏状态和单元状态为全零张量。

        Args:
            batch_size (int): 批大小

        Returns:
            tuple(hidden_state, cell_state): 各形状 [batch_size * n, hid_size]，float64，requires_grad=True
        """
        return tuple(( torch.zeros(batch_size * self.nagents, self.hid_size, requires_grad=True, device=self.device, dtype=torch.float64),
                       torch.zeros(batch_size * self.nagents, self.hid_size, requires_grad=True, device=self.device, dtype=torch.float64)))
    
    def topo_generator(self, gumbel_softmax_mlp, hidden_state, agent_mask, directed=True):
        """
        拓补解码器：根据智能体特征生成通信拓扑图（邻接矩阵）。
       
        参数:
           gumbel_softmax_mlp: 用于判断是否通信的 MLP
           hidden_state: [n, hid_size] 智能体的特征
           agent_mask: [n, 1] 活跃掩码
           directed: 是否为有向图
       
        返回:
           adj: [n, n] 通信邻接矩阵
        """

        n = self.args.nagents
        hid_size = hidden_state.size(-1)

        # 构造所有有序对 (i, j) 的特征拼接：[n, n, 2*hid_size]
        hard_attn_input = torch.cat([hidden_state.repeat(1, n).view(n * n, -1), hidden_state.repeat(n, 1)], dim=1).view(n, -1, 2 * hid_size)

        # Gumbel-Softmax 离散采样：hard=True 输出 one-hot，反向传播仍用软化梯度
        if directed:
            # 有向图：直接对每条有向边独立采样
            hard_attn_output = F.gumbel_softmax(
                gumbel_softmax_mlp(hard_attn_input), hard=True
                )
        else:
            # 无向图：将 (i→j) 和 (j→i) 的 logit 平均后采样，保证 adj 对称
            hard_attn_output = F.gumbel_softmax(
                0.5*gumbel_softmax_mlp(hard_attn_input)+0.5*gumbel_softmax_mlp(hard_attn_input.permute(1,0,2)), hard=True
            )
    
        # 结果形状[n, n, 2] -> [n, n, 1]
        hard_attn_output = torch.narrow(hard_attn_output, dim = 2, start = 1, length = 1)

        # 用 agent_mask 屏蔽死亡智能体的连边（发出端和接收端都需要屏蔽）
        agent_mask = agent_mask.expand(n, n)                  # [n, n]，每列相同（控制发出端）
        agent_mask_transpose = agent_mask.transpose(0, 1)     # [n, n]，每行相同（控制接收端）
        # 最终邻接矩阵：采样边 × 发出端存活 × 接收端存活
        adj = hard_attn_output.squeeze() * agent_mask * agent_mask_transpose
        
        return adj
    
    def get_complete_graph(self, agent_mask):
        """
        生成完全图邻接矩阵（所有存活智能体两两连通），并用 agent_mask 屏蔽死亡智能体。

        Args:
            agent_mask (tensor): 形状 [n, 1]

        Returns:
            adj (tensor): 形状 [n, n]，存活智能体之间为 1，其余为 0
        """
        n = self.args.nagents
        adj = torch.ones(n, n, device=self.device)            # 初始化为全 1（完全图）
        agent_mask = agent_mask.expand(n, n)
        agent_mask_transpose = agent_mask.transpose(0, 1)
        adj = adj * agent_mask * agent_mask_transpose          # 屏蔽发出或接收端已死亡的边
        
        return adj    

    def calculate_entropy_loss(self, alpha):
        """
        计算超图注意力权重的熵正则化损失，鼓励智能体选择多样化的通信伙伴。

        Args:
            alpha (tensor): 注意力权重分布，形状任意，最后一维为分布维度

        Returns:
            entropy_loss (tensor): 标量，= -H(alpha) × entropy_loss_weight
                                   （取负使最大化熵等价于最小化此损失）
        """
        # clamp 防止 log(0) 导致 NaN
        alpha = torch.clamp(alpha, min=1e-4)
        # 计算信息熵 H(alpha) = -Σ α·log₂(α)，沿最后一维求和，再对 batch 取均値
        entropy_loss = - (alpha * torch.log2(alpha)).sum(-1).mean()
        return entropy_loss * self.args.entropy_loss_weight
