import torch
import torch.nn as nn
import torch.nn.functional as F

# ==========================================
# 工具模块
# ==========================================

class LayerNorm(nn.Module):
    def __init__(self, hidden_size, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states):
        variance = hidden_states.to(torch.float32).pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        if self.weight.dtype in [torch.float16, torch.bfloat16]:
            hidden_states = hidden_states.to(self.weight.dtype)
        return self.weight * hidden_states

class GatedFusion(nn.Module):
    """
    通用门控融合单元: Gated Residual Connection
    Output = x + Gate(x, context) * context
    """
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.linear_gate = nn.Linear(dim * 2, dim)
        self.dropout = nn.Dropout(dropout)
        # 这里的 norm 移到外部并行融合后统一做，或者保留皆可。
        # 为了配合并行结构，我们这里只计算 delta，不加 x。
        
    def forward(self, x, context):
        """
        x: 主特征 (Anchor)
        context: 辅助特征
        Returns: 增量 (Delta) = Gate * context
        """
        # 计算门控分数: Sigmoid( Linear([x, context]) ) -> [0, 1]
        concat = torch.cat([x, context], dim=-1)
        gate = torch.sigmoid(self.linear_gate(concat))
        
        # 计算增量信息
        delta = gate * context
        return self.dropout(delta)

# ==========================================
# Stage 1: Parallel Text-Centric Gated Fusion
# ==========================================

class Intra_Modal_Gated_Fusion(nn.Module):
    """
    Stage 1: 以文本为锚点，并行门控融合 Audio, Video, History
    修改为并行结构，避免串行融合导致的特征稀释。
    """
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.dim = dim
        
        # 为每个辅助模态定义一个独立的门控融合器
        # 1: Audio, 2: Video, 3: Global, 4: Self
        self.gates = nn.ModuleList([
            GatedFusion(dim, dropout) for _ in range(4) 
        ])
        
        self.norm = LayerNorm(dim)
        self.final_proj = nn.Linear(dim, dim)

    def forward(self, nodes_5x):
        """
        Input: [Batch, 5, Dim]
        """
        # 拆分节点
        h_text = nodes_5x[:, 0, :]
        contexts = [
            nodes_5x[:, 1, :], # Audio
            nodes_5x[:, 2, :], # Video
            nodes_5x[:, 3, :], # Global History
            nodes_5x[:, 4, :]  # Self History
        ]
        
        # 并行计算所有模态对文本的“修正量”
        deltas = []
        for i, ctx in enumerate(contexts):
            delta = self.gates[i](h_text, ctx)
            deltas.append(delta)
        
        # 聚合: Text + Sum(Deltas)
        # 这样 Text 的原始语义不会被早期模态的偏差带偏
        fused = h_text + sum(deltas)
        
        fused = self.norm(fused)
        return self.final_proj(fused)

# ==========================================
# Stage 2: Bidirectional Gated Hypergraph Convolution
# ==========================================

class GatedHypergraphLayer(nn.Module):
    """
    Stage 2: 节点-边-节点的双门控超图层
    完全替代 Softmax Attention，使用 Sigmoid 门控，数值超级稳定。
    """
    def __init__(self, dim, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.dropout = nn.Dropout(dropout)
        
        # Node -> Edge 聚合
        self.w_n2e = nn.Linear(dim, dim)
        self.gate_n2e = nn.Linear(dim, 1) # 标量门控
        
        # Edge -> Node 更新
        self.w_e2n = nn.Linear(dim, dim)
        self.gate_e2n = nn.Linear(dim, dim) # 向量门控
        
        self.norm = LayerNorm(dim)
        self.act = nn.GELU()
        
        self.layer_scale = nn.Parameter(torch.ones(dim) * 0.1)

    def forward(self, x, H):
        """
        x: [N, Dim]
        H: [N, E] (Values 0~1)
        """
        # ==========================
        # Step 1: Node -> Edge
        # ==========================
        x_proj = self.w_n2e(x) # [N, D]
        node_gate = torch.sigmoid(self.gate_n2e(x)) # [N, 1]
        
        # 加权聚合
        H_weighted = H * node_gate
        
        # [改进] 去掉除以 Degree 的操作，改用纯加权求和，依靠 LayerScale 控制幅度
        # 这样即使连接很多节点，特征也不会被稀释
        # Aggregation: X^T * H_weighted -> [E, D]
        e_features = torch.mm(x_proj.t(), H_weighted).t()
        
        e_features = self.act(e_features)
        
        # ==========================
        # Step 2: Edge -> Node
        # ==========================
        e_proj = self.w_e2n(e_features) # [E, D]
        edge_gate = torch.sigmoid(self.gate_e2n(e_features)) # [E, D]
        
        e_gated = e_proj * edge_gate * self.layer_scale # [E, D] * Scale

        # === 关键修复: Degree Normalization (Edge -> Node) ===
        # 计算每个节点连接了多少"有效"边
        # 注意: 这里用 H 原值或者 H_weighted 都可以，通常用 H 表示拓扑结构
        deg_node = torch.sum(H, dim=1, keepdim=True) + 1e-6 # [N, 1]
        
        # 聚合: (E_gated^T * H^T) / Degree
        x_update = torch.mm(e_gated.t(), H.t()).t() # [N, D]
        x_update = x_update / deg_node
        
        # Scale & Residual
        x_update = self.dropout(x_update) * self.layer_scale
        x_new = self.norm(x + x_update)
        
        return x_new

class Inter_Modal_Interaction(nn.Module):
    def __init__(self, dim, num_layers=2, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GatedHypergraphLayer(dim, dropout) for _ in range(num_layers)
        ])
        
    def forward(self, x, H):
        for layer in self.layers:
            x = layer(x, H)
        return x

class Emotion_Prototype_Contrastive_Loss(nn.Module):
    """
    原型对比 Loss: 拉近最终节点特征与情感原型的距离
    """
    def __init__(self, feature_dim, num_classes, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.prototypes = nn.Parameter(torch.randn(num_classes, feature_dim))
        nn.init.orthogonal_(self.prototypes)
        
    def forward(self, features, labels):
        # 过滤 -1 (padding)
        mask = labels != -1
        if not mask.any():
            return torch.tensor(0.0, device=features.device)
            
        features = features[mask]
        labels = labels[mask]
        
        features = F.normalize(features, dim=1)
        prototypes = F.normalize(self.prototypes, dim=1)
        
        logits = torch.matmul(features, prototypes.T) / self.temperature
        loss = F.cross_entropy(logits, labels)
        return loss

def hyperedge_structure_loss(H_implicit_part, labels):
    """
    结构 Loss: 仅监督 H_implicit 的前 K 列 (情感相关列)
    H_implicit_part: [Batch, Num_Emotion_Classes]
    """
    mask_idx = labels != -1
    if not mask_idx.any():
        return torch.tensor(0.0, device=H_implicit_part.device)
    
    H_valid = H_implicit_part[mask_idx] # [N_valid, K_emo]
    labels_valid = labels[mask_idx]     # [N_valid]
    
    # 构建目标亲和矩阵: 相同 Label 的节点应该在同一条边上激活
    labels_valid = labels_valid.view(-1, 1)
    target_affinity = (labels_valid == labels_valid.T).float()
    
    # 预测亲和矩阵: H * H^T
    pred_affinity = torch.mm(H_valid, H_valid.t())
    pred_affinity = torch.sigmoid(pred_affinity)
    
    mask_diag = 1 - torch.eye(labels_valid.size(0), device=labels_valid.device)
    
    loss = F.binary_cross_entropy(
        pred_affinity * mask_diag, 
        target_affinity * mask_diag
    )
    return loss

# ==========================================
# Implicit Generator (支持部分监督接口)
# ==========================================

class Implicit_Hypergraph_Generator(nn.Module):
    def __init__(self, dim, num_implicit_edges=16):
        super().__init__()
        self.num_implicit_edges = num_implicit_edges
        self.query_proj = nn.Linear(dim, dim)
        self.prototypes = nn.Parameter(torch.Tensor(num_implicit_edges, dim))
        nn.init.xavier_uniform_(self.prototypes)
        
        self.temperature = nn.Parameter(torch.ones(1) * 1.0) 
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        x_query = self.query_proj(x) 
        x_norm = F.normalize(x_query, p=2, dim=1, eps=1e-6)
        p_norm = F.normalize(self.prototypes, p=2, dim=1, eps=1e-6)
        
        similarity = torch.mm(x_norm, p_norm.t())
        H_imp = torch.sigmoid(similarity * self.temperature + self.bias) 
        return H_imp

# ==========================================
# Unified Main Model (集成部分监督逻辑)
# ==========================================

class HGAT_Unified(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size
        
        # 1. 确定类别数 (作为情感专用超边的数量)
        dataset_name = getattr(config, 'dataset', 'meld').lower()
        if 'iemocap' in dataset_name:
            self.num_classes = 6
        else:
            self.num_classes = 7 # MELD
            
        # 2. 确定自由超边数量 (用于捕捉潜在语义)
        # config.num_implicit_edges 是总数 (例如 16)
        # 那么 自由边 = 16 - 7 = 9
        total_implicit = getattr(config, 'num_implicit_edges', 16)
        if total_implicit < self.num_classes:
            # 如果配置的总数小于类别数，强制设为类别数，但这会失去自由边
            print(f"Warning: num_implicit_edges ({total_implicit}) < num_classes ({self.num_classes}). Adjusting to {self.num_classes + 4}.")
            total_implicit = self.num_classes + 4
            
        self.num_latent_edges = total_implicit - self.num_classes
        
        # Stage 1
        self.intra_fusion = Intra_Modal_Gated_Fusion(dim=self.dim, dropout=0.1)
        
        # Stage 2 Gen
        self.implicit_generator = Implicit_Hypergraph_Generator(
            dim=self.dim,
            num_implicit_edges=total_implicit
        )
        
        # Stage 2 Interaction
        self.inter_interaction = Inter_Modal_Interaction(
            dim=self.dim,
            num_layers=getattr(config, 'gat_layers', 2), 
            dropout=0.1
        )
        
        self.output_proj = nn.Linear(self.dim, self.dim)
        self.final_norm = LayerNorm(self.dim)
        
        # Loss Module
        self.proto_loss_fn = Emotion_Prototype_Contrastive_Loss(self.dim, self.num_classes)

        self.output_scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, nodes_5x, speaker_ids=None, emotion_labels=None):
        """
        emotion_labels: [Batch] (索引，-1为忽略)
        """
        batch_size = nodes_5x.size(0)
        
        # 1. Stage 1 Fusion
        nodes_stage1 = self.intra_fusion(nodes_5x)
        
        # 2. Build Graph
        if speaker_ids is not None:
            unique_speakers, inverse_indices = torch.unique(speaker_ids, return_inverse=True)
            num_speakers = len(unique_speakers)
            H_speaker = torch.zeros(batch_size, num_speakers, device=nodes_stage1.device)
            H_speaker.scatter_(1, inverse_indices.unsqueeze(1).to(nodes_stage1.device), 1.0)
        else:
            H_speaker = torch.zeros(batch_size, 0, device=nodes_stage1.device)

        H_implicit = self.implicit_generator(nodes_stage1)
        
        # 3. Concatenate All Edges
        H_total = torch.cat([H_speaker, H_implicit], dim=1)
        
        # 4. Stage 2 Interaction (Gated)
        nodes_final = self.inter_interaction(nodes_stage1, H_total)
        
        # 5. Output
        nodes_final_out = self.output_proj(nodes_final)
        nodes_final_out = self.final_norm(nodes_final_out) * self.output_scale
        
        # === 计算 Loss (实现部分监督) ===
        aux_loss = {}
        if emotion_labels is not None and self.training:
            # A. 原型 Loss (作用于节点特征，不需要切分)
            p_loss = self.proto_loss_fn(nodes_final_out, emotion_labels)
            aux_loss['proto'] = p_loss
            
            # B. 结构 Loss (关键：部分监督)
            # 我们约定 H_implicit 的前 num_classes 列专门负责情感聚类
            # 后面的列 (num_latent_edges) 自由学习
            
            # H_implicit: [Batch, Total_Implicit]
            H_emotion_part = H_implicit[:, :self.num_classes] 
            
            # 只对这部分计算结构 Loss
            s_loss = hyperedge_structure_loss(H_emotion_part, emotion_labels)
            aux_loss['struct'] = s_loss
            
        return nodes_final_out, aux_loss