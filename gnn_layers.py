import math
import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
    
  
class HyperGraphConv(nn.Module):
    # 没有使用，
    def __init__(self, n_edges):
        super(HyperGraphConv, self).__init__()
        # print(n_edges)
        self.W_line = nn.Parameter(torch.ones(n_edges).cuda())
        self.W = None

    # 超图卷积，输入节点特征和超图结构，输出节点特征
    def forward(self, node_features, hyper_graph):
        self.W = torch.diag_embed(self.W_line)
        B_inv = torch.sum(hyper_graph.detach(), dim=-2)
        B_inv = torch.diag_embed(B_inv)
        softmax_w = torch.abs(self.W).detach()
        D_inv = torch.matmul(hyper_graph.detach(), softmax_w).sum(dim=-1)
        D_inv = torch.diag_embed(D_inv)
        D_inv = D_inv **(-0.5)
        B_inv = B_inv **(-1)
        D_inv[D_inv == float('inf')] = 0
        D_inv[D_inv == float('nan')] = 0
        B_inv[B_inv == float('inf')] = 0
        B_inv[B_inv == float('nan')] = 0
        A = torch.bmm(D_inv, hyper_graph)
        A = torch.matmul(A, torch.abs(self.W))
        A = torch.bmm(A, B_inv)
        A = torch.bmm(A, hyper_graph.transpose(-2, -1))
        A = torch.bmm(A, D_inv)
        X = torch.bmm(A, node_features)
        return X
    
class HyperGraph(nn.Module):
    def __init__(self, args):
        super(HyperGraph, self).__init__()
        self.args = args
        self.n_agents = args.nagents
        # self.input_dim = args.hid_size * 3 # (encoded_obs, hidden_state, cell_state)
        # self.input_dim = args.hid_size  
        
        # 观测编码器: 从原始观测生成每个智能体的特征表示
        # args.nagents：场景中的智能体数量。
        # args.hid_size：隐藏层特征维度。
        # args.obs_size：单个智能体的观测维度。
        self.encoder = nn.Linear(args.obs_size, args.hid_size)
        
        # 查询（Query）网络：用于计算智能体间的相似度
        self.wq = nn.Linear(args.obs_size, args.qk_hid_size)
        # 键（Key）网络：与 Query 配对计算注意力
        self.wk = nn.Linear(args.obs_size, args.qk_hid_size)

        # 从节点到边的MLP：节点特征 → 小组共识
        self.node2edge_mlp = nn.Sequential(
            nn.Linear(in_features=args.hid_size, out_features=args.hid_size * 2),
            nn.ReLU(),
            nn.Linear(in_features=args.hid_size * 2, out_features=args.hid_size),
            nn.ReLU(),
        )
        # 从边到节点的MLP：小组共识融合进个体特征
        self.edge2node_mlp = nn.Sequential(
            nn.Linear(in_features=args.hid_size * 2, out_features=args.hid_size * 2),
            nn.ReLU(),
            nn.Linear(in_features=args.hid_size * 2, out_features=args.hid_size),
            nn.ReLU(),
        )
        # 注意力MLP：计算节点对超边的贡献权重
        self.attention_mlp = nn.Sequential(
            nn.Linear(in_features=args.hid_size * 2, out_features=32),
            nn.ReLU(),
            nn.Linear(in_features=32, out_features=1),
            nn.ReLU(),
        ) 
    # 超图编码器：生成一个具体的超图结构（关联矩阵）
    def Hypergraph_generator(self, hidden_state, relate_matrix, scale_factor=2):
        batch = hidden_state.shape[0]
        agent_num = hidden_state.shape[1]
        # 退化为全连接
        if scale_factor == agent_num:
            H_matrix = torch.ones(batch,1,agent_num).type_as(hidden_state)
            return H_matrix
        # 每组大小
        group_size = scale_factor
        # 防止 scale_factor 被设置为 0 或负数时崩溃
        if group_size < 1:
            group_size = 1
        
        # 返回最大的 k 个值及其索引
        _,indice = torch.topk(relate_matrix,dim=2,k=group_size,largest=True) 
        # 初始化关联矩阵为全零 [batch, n_agents, n_agents]
        H_matrix = torch.zeros(batch,agent_num,agent_num).type_as(hidden_state)
        # 根据索引填充值
        H_matrix = H_matrix.scatter(dim=2, index=indice, value=1)

        return H_matrix   # H[i][j] == 1 表示第 i 个智能体应该关联到第 j 条超边

    # 将节点特征聚合到超边
    def node2edge(self, x, H):
        """
        将节点特征聚合到超边

        参数：
           x: 输入的节点特征，形状 [batch, n_agents, hid_size]
           H: 超图关联矩阵，形状 [batch, n_agents, n_edges]

        返回：
           edges: 聚合后的超边特征，形状 [batch, n_edges, hid_size]
        """
        x = self.node2edge_mlp(x) # 先用 MLP 变换节点特征
        edge_init = torch.matmul(H,x) # 将属于超边 j 的所有节点特征相加
        node_num = x.shape[1] # 节点数量
        edge_num = edge_init.shape[1] # 超边数量
        x_rep = (x[:,:,None,:].transpose(2,1)).repeat(1,edge_num,1,1) # 构造节点特征的重复矩阵
        edge_rep = edge_init[:,:,None,:].repeat(1,1,node_num,1) # 构造超边特征的重复矩阵
        node_edge_cat = torch.cat((x_rep,edge_rep),dim=-1) # 拼接节点和超边特征
        attention_weight = self.attention_mlp(node_edge_cat)[:,:,:,0] # 用 MLP 计算注意力权重:attention_weight[b][j][i] = 节点 i 对超边 j 的注意力分数
        H_weight = attention_weight * H # 应用超图掩码：只保留 H=1 位置的权重
        H_weight = F.softmax(H_weight,dim=2)# 对于每条超边 j，归一化所有节点对它的贡献权重
        H_weight = H_weight * H # 再次应用掩码，确保不属于超边的节点权重为 0
        edges = torch.matmul(H_weight,x) # 加权聚合
        return edges
    
    # 将超边特征聚合回节点
    def edge2node(self, edge_feat, node_feat, H):
        """
        将超边特征聚合回节点
       
        参数：
           edge_feat: 超边特征 [batch, n_agents, hid_size]
           node_feat: 原始节点特征 [batch, n_agents, hid_size]
           H: 超图关联矩阵 [batch, n_agents, n_agents]
       
        返回：
           node_feature: 更新后的节点特征 [batch, n_agents, hid_size]
        """
        # 将超边特征和节点特征拼接
        node_feature = torch.cat((torch.matmul(H.permute(0,2,1), edge_feat), node_feat),dim=-1)
        # 除以节点数量归一化与 MLP 变换
        node_feature = self.edge2node_mlp(node_feature / node_feature.shape[1])
        return node_feature
    
    # 生成超边特征
    def edgefeat_generate(self, hidden_state): # from observations generate hypergraph
        """
        生成超边特征

        参数：
            hidden_state: 输入的节点特征，通常是每个智能体的隐藏状态 [batch, n_agents, hid_size]
        
        返回：
            edges: 生成的超边特征 [batch, n_edges, hid_size]
            agent_features: 输入的节点特征经过编码器变换后的特征 [batch, n_agents, hid_size]
            H: 生成的超图关联矩阵 [batch, n_agents, n_edges]
        """
        # TODO: use respective wq and wk to compute attention, similar to ga-comm
        
        # 为每个智能体生成特征向量
        agent_features = F.relu(self.encoder(hidden_state)) # from observations generate features for each agent
        # 计算智能体之间的相似度矩阵
        q = self.wq(hidden_state)
        # k = self.wk(hidden_state)
        # size of 1 * N x N

        # 计算相似度矩阵
        similar_matrix = torch.matmul(q, q.permute(0,2,1)) / np.sqrt(self.args.qk_hid_size)        
        
        # 相似度矩阵，relate_matrix[i][j] 表示第 i 个智能体和第 j 个智能体的相似度
        # H[i][j] == 1 表示第 i 个智能体与第 j 个智能体相关。每个智能体维护一条超边
        
        # 生成超图关联矩阵 H
        H = self.Hypergraph_generator(agent_features, similar_matrix, scale_factor=agent_features.shape[1] // 4) # e.g. agent_num == 40, choose top10 agents
        # 将节点特征聚合到超边
        edges = self.node2edge(agent_features, H)
        return edges, agent_features, H
    
    def forward(self, hidden_state):
        """
        前向传播函数，输入是每个智能体的隐藏状态，输出是更新后的节点特征和超图结构
        
        输入：
            hidden_state: 每个智能体的隐藏状态 [batch, n_agents, hid_size]
            
        输出：更新后的节点特征和超图结构 [batch, n_agents, hid_size], [batch, n_agents, n_edges]
        """
        # TODO: obs can be replaced by hidden_state generated by LSTM
        # hidden_state = hidden_state.unsqueeze(0)

        # 从观测生成超边特征
        edge_features, agent_features, H = self.edgefeat_generate(hidden_state) # from observations generate hyperedge features
        # 将超边特征传播回节点
        agent_features = self.edge2node(edge_features, agent_features, H)
        
        # entropy_loss = self.calculate_entropy_loss(hidden_state, hidden_state)
        return agent_features, H # H[i][j] == 1: i-th agent is in j-th edge
    
    # 计算熵损失
    def calculate_entropy_loss(self, q, k):

        """
        计算用于正则化的熵损失

        参数：
            q: 查询向量 [batch, n_agents, qk_hid_size]
            k: 键向量 [batch, n_agents, qk_hid_size]

        返回：
            entropy_loss: 熵损失值，用于鼓励多样化的注意力
        """
        # 生成查询
        query = self.wq(q.detach())
        # 生成键
        key = self.wk(k.detach())
        # 计算注意力分数
        alpha = torch.matmul(query, key.permute(0,2,1)) / np.sqrt(self.args.qk_hid_size)  
        # 裁剪到最小值 0.0001，避免 log(0) = -inf
        alpha = torch.clamp(alpha, min=1e-4)
        #@ 信息熵公式：H(X) = -Σ p(x) log p(x)
        entropy_loss = - (alpha * torch.log2(alpha)).sum(-1).mean()
        return entropy_loss * 0.001
      
class GAT(nn.Module):

    def __init__(self, in_features, out_features, dropout, negative_slope, num_heads=1, bias=True, self_loop_type=2, average=False, normalize=False):
        """
        图注意力层（GAT）初始化。

        Args:
            in_features (int):      输入节点的特征维度
            out_features (int):     每个注意力头的输出特征维度
            dropout (float):        注意力系数的 Dropout 概率
            negative_slope (float): LeakyReLU 负半轴斜率
            num_heads (int):        多头注意力头数，默认 1
            bias (bool):            是否在聚合输出后加偏置
            self_loop_type (int):
                0 — 强制去掉自环；
                1 — 强制加入自环；
                其他（默认 2）— 保持输入邻接矩阵不变
            average (bool):         True 则对所有头输出取均值；False 则直接拼接
            normalize (bool):       True 则在用通信图清零权重后对系数重新归一化
        """
        super(GAT, self).__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.num_heads = num_heads
        self.self_loop_type = self_loop_type
        self.average = average
        self.normalize = normalize

        # 线性变换矩阵 W：将节点特征从 in_features 映射到 num_heads * out_features
        self.W = nn.Parameter(torch.zeros(size=(in_features, num_heads * out_features)))
        # 注意力权重向量：a_i 作用于"发出端"特征，a_j 作用于"接收端"特征
        # GAT 注意力分数公式：e_ij = LeakyReLU(a_i^T·h_i + a_j^T·h_j)
        # 形状均为 [num_heads, out_features, 1]
        self.a_i = nn.Parameter(torch.zeros(size=(num_heads, out_features, 1)))
        self.a_j = nn.Parameter(torch.zeros(size=(num_heads, out_features, 1)))
        if bias:
            # average=True 时输出维度为 out_features；False 时为 num_heads * out_features（多头拼接）
            if average:
                self.bias = nn.Parameter(torch.DoubleTensor(out_features))
            else:
                self.bias = nn.Parameter(torch.DoubleTensor(num_heads * out_features))
        else:
            self.register_parameter('bias', None)
        
        self.leakyrelu = nn.LeakyReLU(self.negative_slope)
        
        self.reset_parameters()
        
    def reset_parameters(self):
        """
        神经网络权重初始化
        使用 Xavier 正态分布初始化 GAT 层所有可学习参数。
        gain 根据 ReLU 激活函数计算，使初始化方差适配后续激活；偏置初始化为 0。
        """
        gain = nn.init.calculate_gain('relu')
        nn.init.xavier_normal_(self.W.data, gain=gain)
        nn.init.xavier_normal_(self.a_i.data, gain=gain)
        nn.init.xavier_normal_(self.a_j.data, gain=gain)
        if self.bias is not None:
            nn.init.zeros_(self.bias.data)

    def forward(self, input, adj):
        """
        图注意力层前向传播，消息分发和聚合。

        Args:
            input (tensor): 节点输入特征，形状 [N, in_features]，N 为智能体数量
            adj (tensor):   通信图邻接矩阵（由拓扑生成器学习得到），形状 [N, N]

        Returns:
            output (tensor): 聚合后的节点输出特征：
                average=True  → [N, out_features]
                average=False → [N, num_heads * out_features]
        """

        # 线性变换：input × W → view 为 [N, num_heads, out_features]
        h = torch.mm(input, self.W).view(-1, self.num_heads, self.out_features)
        N = h.size()[0]
    
        # 根据 self_loop_type 修改邻接矩阵的自环情况
        if self.self_loop_type == 0:
            # 强制去掉自环：adj 与 (全1矩阵 - 单位矩阵) 逐元素相乘，将对角线清零
            adj = adj * (torch.ones(N, N) - torch.eye(N, N))
        elif self.self_loop_type == 1:
            # 强制加入自环：先用单位矩阵覆盖对角线，再叠加其他连边（防止对角线被重复计入）
            adj = torch.eye(N, N, device=adj.device) + adj * (torch.ones(N, N, device=adj.device) - torch.eye(N, N, device=adj.device))
        else:
            # 保持原邻接矩阵不变（默认行为）
            pass
        
        e = []
        # 逐头计算未归一化注意力分数（对所有有序节点对 i→j）
        # 原始 GAT 公式：e_ij = LeakyReLU(a^T · [W·h_i ‖ W·h_j]) = a_i^T·h_i + a_j^T·h_j
        for head in range(self.num_heads):
            # coeff_i[i] = a_i^T · h_i，形状 [N, 1]
            coeff_i = torch.mm(h[:, head, :], self.a_i[head, :, :])
            # coeff_j[j] = a_j^T · h_j，形状 [N, 1]
            coeff_j = torch.mm(h[:, head, :], self.a_j[head, :, :])
            # 广播相加：coeff[i, j] = coeff_i[i] + coeff_j[j]，形状 [N, N]
            # coeff_i.expand(N, N)：每行相同（固定 i 遍历 j）
            # coeff_j.transpose(0,1).expand(N, N)：每列相同（固定 j 遍历 i）
            coeff = coeff_i.expand(N, N) + coeff_j.transpose(0, 1).expand(N, N)
            coeff = coeff.unsqueeze(-1)  # [N, N, 1]
            e.append(coeff)
        
        # 拼接所有头 → [N, N, num_heads]，再经 LeakyReLU 激活（TODO：系数过大可考虑正则化）
        e = self.leakyrelu(torch.cat(e, dim=-1))
        # 将邻接矩阵扩展到多头维度：[N, N] → [N, N, num_heads]
        adj = adj.unsqueeze(-1).expand(N, N, self.num_heads)
        
        # 用通信图掩码清零，再沿 dim=1（发送方维度）做 Softmax 归一化
        attention = e * adj
        attention = F.softmax(attention, dim=1)
        # Softmax 后再次乘以 adj：将不连通边的权重强制归零，可保留 adj 的梯度，使通信图的学习信号能正常反向传播
        attention = attention * adj


        # normalize=True ：归一化
        if self.normalize:
            if self.self_loop_type != 1:
                attention += 1e-15  # 防除零：无自环时某行可能全为 0
            attention = attention / attention.sum(dim=1).unsqueeze(dim=1).expand(N, N, self.num_heads)
            attention = attention * adj  # 归一化后再次清零不连通边
        
        # 对注意力系数做 Dropout（仅训练阶段生效）
        attention = F.dropout(attention, self.dropout, training=self.training)
        # 逐头计算聚合输出：h'_i = Σ_j α_ij · h_j（对每个接收节点 i，加权求和所有发送节点 j 的特征）
        output = []
        for head in range(self.num_heads):
            h_prime = torch.matmul(attention[:, :, head], h[:, head, :])
            output.append(h_prime)
        if self.average:
            # 多头平均：对所有头的输出取均值 → [N, out_features]
            output = torch.mean(torch.stack(output, dim=-1), dim=-1)
        else:
            # 多头拼接：将所有头的输出在特征维度拼接 → [N, num_heads * out_features]
            output = torch.cat(output, dim=-1)
        
        if self.bias is not None:
            output += self.bias

        return output
    # 打印模型结构和参数信息
    def __repr__(self):
        return self.__class__.__name__ + '(in_features={}, out_features={})'.format(self.in_features, self.out_features)
  