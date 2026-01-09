import torch
import torch.nn as nn
import torch.nn.functional as F
import math

def robust_masked_softmax(logits, mask, dim):
    """
    安全的 Softmax，防止某一整行/列被 Mask 掉导致梯度 NaN。
    logits: [Batch, ..., Dim, ...]
    mask: [Batch, ..., Dim, ...] (1.0 for keep, 0.0 for mask)
    dim: Softmax dimension
    """
    # 1. 检查是否有一整行/列全是 0 (即完全被 Mask 掉的情况)
    # sum(dim, keepdim=True) -> [Batch, ..., 1, ...]
    # 如果 sum == 0，说明这一维度全是 masked
    valid_count = mask.sum(dim=dim, keepdim=True)
    is_completely_masked = (valid_count < 1e-6) # Bool Tensor
    
    # 2. 临时修复 Mask
    # 对于那些完全被 Mask 的行，我们将 Mask 临时设为 1 (允许 Softmax 计算均匀分布)
    # 这样 Softmax 的输入就不会全是 -1e9，梯度就安全了
    mask_safe = mask.masked_fill(is_completely_masked, 1.0)
    
    # 3. 标准 Masked Fill
    # 此时 logits 不会全变成 -1e9
    logits_safe = logits.masked_fill(mask_safe == 0, -1e9)
    
    # 4. 计算 Softmax
    attn = F.softmax(logits_safe, dim=dim)
    
    # 5. 后处理：把那些原本完全被 Mask 的行的结果强制置为 0
    # (因为我们在第2步算的是无意义的均匀分布，现在要扔掉)
    attn = attn.masked_fill(is_completely_masked, 0.0)
    
    return attn

# ==========================================
# 论文核心组件: Gated Mechanism (G1 Position)
# ==========================================

class GatedSDPA(nn.Module):
    """
    实现论文公式 (5): Y' = Y * Sigmoid(XW_theta)
    Reference: 
    作用: 引入非线性和输入依赖的稀疏性，消除 Massive Activation 和 Attention Sink。
    """
    def __init__(self, dim):
        super().__init__()
        # 论文推荐 Element-wise Gating (G1)
        self.gate_proj = nn.Linear(dim, dim) 

    def forward(self, attention_output, attention_input):
        """
        attention_output (Y): Attention(Q, K, V) 的结果
        attention_input (X): 用于生成 Gate Score 的输入 (通常是 Pre-Norm 的状态)
        """
        gate_score = torch.sigmoid(self.gate_proj(attention_input))
        return attention_output * gate_score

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

# ==========================================
# Stage 1: Intra-Modal Fusion (Gated Self-Attention)
# ==========================================

class GatedTransformerLayer(nn.Module):
    """
    重写 Transformer Layer 以插入 Gate。
    对应论文 Figure 1 中的 G1 位置 (SDPA Output Gate)。
    """
    def __init__(self, dim, num_heads=4, dropout=0.1, dim_feedforward=None):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(dim, num_heads, dropout=dropout, batch_first=True)
        
        # === 论文优化点: 这里的 G1 Gate ===
        self.gate = GatedSDPA(dim)
        
        self.norm1 = LayerNorm(dim)
        self.norm2 = LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)
        
        if dim_feedforward is None:
            dim_feedforward = dim * 4
        self.linear1 = nn.Linear(dim, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, dim)
        self.activation = nn.GELU()

    def forward(self, src):
        # 1. Self-Attention
        # src: [B, Seq, Dim]
        attn_output, _ = self.self_attn(src, src, src)
        
        # === 应用论文优化: Gated SDPA ===
        # 使用输入 src (即 X) 来控制 Gate，作用于 Attention Output (即 Y)
        # 论文指出这种 Query-dependent 的稀疏性能过滤无关上下文
        attn_output = self.gate(attn_output, src)
        
        # Residual & Norm
        src = self.norm1(src + self.dropout(attn_output))
        
        # 2. Feed Forward
        ff_output = self.linear2(self.dropout(self.activation(self.linear1(src))))
        src = self.norm2(src + self.dropout(ff_output))
        
        return src

class Intra_Modal_Fusion(nn.Module):
    """
    Stage 1: 处理单句话内部的 5 个节点 {Text, Audio, Video, Global_Hist, Self_Hist}
    使用 Gated Transformer 进行融合。
    """
    def __init__(self, dim, num_heads=4, dropout=0.1, num_layers=1):
        super().__init__()
        # 1. 保持 Gated Self-Attention (全模态交互，利用 Gate 过滤噪音)
        self.layers = nn.ModuleList([
            GatedTransformerLayer(dim, num_heads, dropout) for _ in range(num_layers)
        ])
        
        # 2. 修改：Text-Guided Pooling (而不是简单的 Tanh Pooling)
        # 用 Text 节点作为 Query，去 "萃取" 经过交互后的全模态信息
        self.final_attention = nn.MultiheadAttention(dim, num_heads=1, batch_first=True)
        self.final_gate = GatedSDPA(dim) # 再次应用论文的 Gate
        self.norm = LayerNorm(dim)

    def forward(self, x_5_nodes):
        # x_5_nodes 排列假设: [Batch, 5, Dim] 
        # 假设 index 0 是 Text, 1是Audio, 2是Video...
        
        # Step 1: 全模态交互 (Gated Self-Attention)
        # 此时 x_out 中的每个节点都已经融合了其他模态的信息
        x_ctx = x_5_nodes
        for layer in self.layers:
            x_ctx = layer(x_ctx) # [B, 5, Dim]
            
        # Step 2: 提取 Text 节点作为 Query
        text_node = x_ctx[:, 0:1, :] # [B, 1, Dim]
        
        # Step 3: Text-Guided Fusion
        # Query = Text Node
        # Key/Value = 所有 5 个节点 (包含了交互后的上下文)
        attn_out, _ = self.final_attention(query=text_node, key=x_ctx, value=x_ctx)
        
        # 应用论文 Gate: 确保 Text Query 聚合来的信息是高质量的
        attn_out = self.final_gate(attn_out, text_node)
        
        # Residual + Norm
        x_fused = self.norm(text_node + attn_out).squeeze(1) # [B, Dim]
        
        return x_fused

# ==========================================
# Stage 2: Inter-Utterance Interaction (Gated Hypergraph Attention)
# ==========================================

class MultiHeadHypergraphAttention(nn.Module):
    """
    Stage 2 (Gated Version): 
    在 Edge-to-Node 更新阶段加入 Gating，模拟 SDPA 的 G1 Gate 效果。
    """
    def __init__(self, dim, num_heads=8, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        
        self.dropout = nn.Dropout(dropout)
        
        # Feature projections
        self.w_n2e = nn.Linear(dim, dim)
        self.w_e2n = nn.Linear(dim, dim)
        
        # Attention scoring projections
        self.a_n2e = nn.Linear(dim, num_heads) 
        self.a_e2n = nn.Linear(dim, num_heads)
        
        # === 论文优化点: Hypergraph 专属 Gate ===
        # 在节点更新（Edge->Node）后使用，因为这步对应 Attention 的 Value 聚合
        self.gate = GatedSDPA(dim)
        
        self.norm = LayerNorm(dim)
        self.act = nn.GELU()

    def forward(self, x, H):
        """
        x: [N, Dim] (Nodes)
        H: [N, E] (Incidence Matrix)
        """
        batch_size = x.size(0)
        num_edges = H.size(1)
        
        # --- Step 1: Node to Edge (Aggregation) ---
        x_proj = self.w_n2e(x).view(batch_size, self.num_heads, self.head_dim) # [N, h, d]
        node_logits = self.a_n2e(x) # [N, h]
        
        # Mask preparation
        H_expanded = H.unsqueeze(1) 
        mask = (H_expanded > 1e-6).float()
        
        logits_expanded = node_logits.unsqueeze(2) # [N, h, 1]
        scores_n2e = logits_expanded.expand(-1, -1, num_edges)
        attn_n2e = robust_masked_softmax(scores_n2e, mask, dim=0)
        
        # Aggregate
        e_features = torch.einsum('nhd, nhe -> ehd', x_proj, attn_n2e)
        e_features = self.act(e_features)
        
        # --- Step 2: Edge to Node (Update) ---
        e_flat = e_features.reshape(num_edges, self.dim)
        e_proj = self.w_e2n(e_flat).view(num_edges, self.num_heads, self.head_dim) # [E, h, d]
        
        edge_logits = self.a_e2n(e_flat) # [E, h]
        edge_logits_expanded = edge_logits.unsqueeze(2) # [E, h, 1]
        
        # mask shape: [N, 1, E], 需要 transpose 成 [E, 1, N]
        mask_t = mask.permute(2, 1, 0) 
        
        scores_e2n = edge_logits_expanded.expand(-1, -1, batch_size) # [E, h, N]
        # dim=0 (Edge维度): 某个 Node 是否连接了任何 Edge?
        attn_e2n = robust_masked_softmax(scores_e2n, mask_t, dim=0)
        
        # Update
        x_update = torch.einsum('ehd, ehn -> nhd', e_proj, attn_e2n)
        x_update = x_update.reshape(batch_size, self.dim)
        
        # Gated Update
        x_update_gated = self.gate(x_update, x)
        x_new = self.norm(x + self.dropout(x_update_gated))
        
        return x_new

class Inter_Modal_Interaction(nn.Module):
    def __init__(self, dim, num_heads=8, num_layers=2, dropout=0.1):
        super().__init__()
        # 修改点：接收 num_heads 参数并传给 MultiHeadHypergraphAttention
        self.layers = nn.ModuleList([
            MultiHeadHypergraphAttention(dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)
        ])
        
    def forward(self, x, H):
        for layer in self.layers:
            x = layer(x, H)
        return x

# ==========================================
# Implicit Generator (保持不变，但增加数值稳定性)
# ==========================================

class Implicit_Hypergraph_Generator(nn.Module):
    def __init__(self, dim, num_implicit_edges=8):
        super().__init__()
        self.num_implicit_edges = num_implicit_edges
        self.query_proj = nn.Linear(dim, dim)
        self.prototypes = nn.Parameter(torch.Tensor(num_implicit_edges, dim))
        nn.init.xavier_uniform_(self.prototypes)
        
    def forward(self, x):
        x_query = self.query_proj(x) 
        x_norm = F.normalize(x_query, p=2, dim=1, eps=1e-6)
        p_norm = F.normalize(self.prototypes, p=2, dim=1, eps=1e-6)
        similarity = torch.mm(x_norm, p_norm.t())
        H_imp = torch.sigmoid(similarity * 5.0) 
        return H_imp

# ==========================================
# Unified Main Model
# ==========================================

class HGAT_Unified(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size
        
        # Stage 1: 使用 Gated Transformer
        # 修改点：应用 num_heads1
        self.intra_fusion = Intra_Modal_Fusion(
            dim=self.dim, 
            num_heads=getattr(config, 'num_heads1', 4), 
            dropout=0.1, 
            num_layers=1 
        )
        
        # Stage 2 Components
        self.implicit_generator = Implicit_Hypergraph_Generator(
            dim=self.dim,
            num_implicit_edges=getattr(config, 'num_implicit_edges', 8)
        )
        
        # Stage 2: 使用 Gated Hypergraph Attention
        # 修改点：应用 num_heads2
        self.inter_interaction = Inter_Modal_Interaction(
            dim=self.dim,
            num_heads=getattr(config, 'num_heads2', 8),
            num_layers=getattr(config, 'gat_layers', 2), 
            dropout=0.1
        )
        
        self.output_proj = nn.Linear(self.dim, self.dim)
        self.final_norm = LayerNorm(self.dim)

    def forward(self, nodes_5x, speaker_ids=None):
        batch_size = nodes_5x.size(0)
        
        # Stage 1
        nodes_stage1 = self.intra_fusion(nodes_5x)
        
        # Stage 2: Build Graph
        if speaker_ids is not None:
            unique_speakers, inverse_indices = torch.unique(speaker_ids, return_inverse=True)
            num_speakers = len(unique_speakers)
            H_speaker = torch.zeros(batch_size, num_speakers, device=nodes_stage1.device)
            H_speaker.scatter_(1, inverse_indices.unsqueeze(1).to(nodes_stage1.device), 1.0)
        else:
            H_speaker = torch.zeros(batch_size, 0, device=nodes_stage1.device)

        H_implicit = self.implicit_generator(nodes_stage1)
        H_total = torch.cat([H_speaker, H_implicit], dim=1)
        
        # Stage 2: Interaction
        nodes_final = self.inter_interaction(nodes_stage1, H_total)
        
        # Output
        nodes_final = self.output_proj(nodes_final)
        nodes_final = torch.tanh(nodes_final) # 保持数值稳定
        
        return nodes_final

# ==========================================
# 新增: 隐式超边生成器 (带结构监督接口)
# ==========================================
class Implicit_Hypergraph_Generator(nn.Module):
    def __init__(self, dim, num_implicit_edges=8):
        super().__init__()
        self.num_implicit_edges = num_implicit_edges
        self.query_proj = nn.Linear(dim, dim)
        self.prototypes = nn.Parameter(torch.Tensor(num_implicit_edges, dim))
        nn.init.xavier_uniform_(self.prototypes)
        
    def forward(self, x):
        x_query = self.query_proj(x) 
        x_norm = F.normalize(x_query, p=2, dim=1, eps=1e-6)
        p_norm = F.normalize(self.prototypes, p=2, dim=1, eps=1e-6)
        
        # Similarity: [N, E]
        similarity = torch.mm(x_norm, p_norm.t())
        
        # 使用 Sigmoid 归一化到 0-1，表示节点属于某条超边的概率
        H_imp = torch.sigmoid(similarity * 5.0) 
        return H_imp

# ==========================================
# 新增: 损失函数模块
# ==========================================

class Emotion_Prototype_Contrastive_Loss(nn.Module):
    def __init__(self, feature_dim, num_classes, temperature=0.07):
        super().__init__()
        self.temperature = temperature
        self.num_classes = num_classes
        # 可学习的原型: [Num_Classes, Dim]
        self.prototypes = nn.Parameter(torch.randn(num_classes, feature_dim))
        nn.init.orthogonal_(self.prototypes)
        
    def forward(self, features, labels):
        # features: [Batch, Dim]
        # labels: [Batch] (Indices)
        
        # 过滤掉标签为 -1 (padding/ignore) 的样本
        mask = labels != -1
        if not mask.any():
            return torch.tensor(0.0, device=features.device)
            
        features = features[mask]
        labels = labels[mask]
        
        features = F.normalize(features, dim=1)
        prototypes = F.normalize(self.prototypes, dim=1)
        
        # Logits: [Batch, Num_Classes]
        logits = torch.matmul(features, prototypes.T) / self.temperature
        
        # Cross Entropy 形式的对比损失
        loss = F.cross_entropy(logits, labels)
        return loss

def hyperedge_structure_loss(H_implicit, labels):
    """
    H_implicit: [Batch, Num_Edges] (0~1)
    labels: [Batch]
    """
    # 1. 过滤无效标签
    mask_idx = labels != -1
    if not mask_idx.any():
        return torch.tensor(0.0, device=H_implicit.device)
    
    H_valid = H_implicit[mask_idx] # [N_valid, E]
    labels_valid = labels[mask_idx] # [N_valid]
    
    # 2. 构建目标亲和矩阵 (Target Affinity)
    # 如果两个节点标签相同，它们应该在同一条超边上有高响应
    # [N_valid, 1] == [1, N_valid] -> [N_valid, N_valid]
    labels_valid = labels_valid.view(-1, 1)
    target_affinity = (labels_valid == labels_valid.T).float()
    
    # 3. 计算预测亲和矩阵 (Predicted Affinity via Hyperedges)
    # H * H^T 表示两个节点共同从属的程度
    # H: [N, E], H^T: [E, N] -> [N, N]
    pred_affinity = torch.mm(H_valid, H_valid.t())
    # 归一化到 0-1 (因为 H 本身是 sigmoid 后的，mm 可能会 > 1，这里用 sigmoid 再次压平或者 min-max)
    # 或者直接对 pred_affinity 做 BCE，前提是 pred_affinity 在 0-1。
    # 由于 H 在 0-1，H*H^T 最大可能是 E。所以用 Sigmoid 压一下比较安全。
    pred_affinity = torch.sigmoid(pred_affinity)
    
    # 4. 计算 BCE Loss (只计算非对角线，避免自己和自己对比)
    mask_diag = 1 - torch.eye(labels_valid.size(0), device=labels_valid.device)
    
    loss = F.binary_cross_entropy(
        pred_affinity * mask_diag, 
        target_affinity * mask_diag
    )
    return loss

# ==========================================
# Unified Main Model (修改后)
# ==========================================

class HGAT_Unified(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.dim = config.hidden_size
        
        # 1. 自动判断类别数
        dataset_name = getattr(config, 'dataset', 'meld').lower()
        if 'iemocap' in dataset_name:
            self.num_classes = 6
        else:
            # meld or default
            self.num_classes = 7
            
        # Stage 1
        # 修改点：应用 config.num_heads1
        self.intra_fusion = Intra_Modal_Fusion(
            dim=self.dim, 
            num_heads=getattr(config, 'num_heads1', 4), 
            dropout=0.1, 
            num_layers=1 
        )
        
        # Stage 2 Components
        self.implicit_generator = Implicit_Hypergraph_Generator(
            dim=self.dim,
            num_implicit_edges=getattr(config, 'num_implicit_edges', 16)
        )
        
        # Stage 2: Interaction
        # 修改点：应用 config.num_heads2
        self.inter_interaction = Inter_Modal_Interaction(
            dim=self.dim,
            num_heads=getattr(config, 'num_heads2', 8),
            num_layers=getattr(config, 'gat_layers', 2), 
            dropout=0.1
        )
        
        self.output_proj = nn.Linear(self.dim, self.dim)
        self.final_norm = LayerNorm(self.dim)
        
        # === 新增: 对比学习模块 ===
        self.proto_loss_fn = Emotion_Prototype_Contrastive_Loss(self.dim, self.num_classes)

    def forward(self, nodes_5x, speaker_ids=None, emotion_labels=None):
        """
        emotion_labels: [Batch_Size] (Int indices, -1 for unknown/padding)
        """
        batch_size = nodes_5x.size(0)
        
        # Stage 1
        nodes_stage1 = self.intra_fusion(nodes_5x)
        
        # Stage 2: Build Graph
        # A. Speaker Edges
        if speaker_ids is not None:
            unique_speakers, inverse_indices = torch.unique(speaker_ids, return_inverse=True)
            num_speakers = len(unique_speakers)
            H_speaker = torch.zeros(batch_size, num_speakers, device=nodes_stage1.device)
            H_speaker.scatter_(1, inverse_indices.unsqueeze(1).to(nodes_stage1.device), 1.0)
        else:
            H_speaker = torch.zeros(batch_size, 0, device=nodes_stage1.device)

        # B. Implicit Edges
        H_implicit = self.implicit_generator(nodes_stage1)
        H_total = torch.cat([H_speaker, H_implicit], dim=1)
        
        # Stage 2: Interaction
        nodes_final = self.inter_interaction(nodes_stage1, H_total)
        
        # Output Projection
        nodes_final_out = self.output_proj(nodes_final)
        nodes_final_out = torch.tanh(nodes_final_out)
        
        # === 计算辅助 Loss ===
        aux_loss = 0.0
        if emotion_labels is not None and self.training:
            # 1. 结构 Loss (监督 H_implicit)
            # 使用 nodes_stage1 对应的 H_implicit 进行监督
            H_supervised = H_implicit[:, :self.num_classes] 
            s_loss = hyperedge_structure_loss(H_supervised, emotion_labels)
            
            # 2. 原型 Loss (监督 Output Features)
            # 让最终输出特征靠近情感原型
            p_loss = self.proto_loss_fn(nodes_final_out, emotion_labels)
            
            # 返回字典供外部加权
            return nodes_final_out, {'proto': p_loss, 'struct': s_loss}
            
        return nodes_final_out, {}