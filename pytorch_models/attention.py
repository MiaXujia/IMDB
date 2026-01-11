"""
注意力机制模块
PyTorch实现，基于原Keras版本重构
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttentionLayer(nn.Module):
    """
    注意力层实现
    基于论文: "Hierarchical Attention Networks for Document Classification"
    """
    
    def __init__(self, hidden_size: int, bias: bool = True):
        super(AttentionLayer, self).__init__()
        self.hidden_size = hidden_size
        self.bias = bias
        
        # 注意力权重矩阵
        self.W = nn.Linear(hidden_size, hidden_size, bias=False)
        if self.bias:
            self.b = nn.Parameter(torch.zeros(hidden_size))
        
        # 初始化权重
        nn.init.xavier_uniform_(self.W.weight)
    
    def forward(self, x, mask=None):
        """
        前向传播
        Args:
            x: 输入张量 (batch_size, seq_len, hidden_size)
            mask: 掩码张量 (batch_size, seq_len)
        Returns:
            output: 加权后的输出 (batch_size, hidden_size)
        """
        # 计算注意力分数
        uit = self.W(x)  # (batch_size, seq_len, hidden_size)
        
        if self.bias:
            uit = uit + self.b
        
        uit = torch.tanh(uit)
        
        # 计算注意力权重
        # 这里简化为对hidden_size维度求和，然后softmax
        attention_scores = torch.sum(uit, dim=-1)  # (batch_size, seq_len)
        
        # 应用掩码
        if mask is not None:
            attention_scores = attention_scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(attention_scores, dim=-1)  # (batch_size, seq_len)
        
        # 加权求和
        attention_weights = attention_weights.unsqueeze(-1)  # (batch_size, seq_len, 1)
        weighted_output = torch.sum(x * attention_weights, dim=1)  # (batch_size, hidden_size)
        
        return weighted_output


class MultiHeadAttention(nn.Module):
    """
    多头注意力机制
    """
    
    def __init__(self, hidden_size: int, num_heads: int = 8, dropout: float = 0.1):
        super(MultiHeadAttention, self).__init__()
        assert hidden_size % num_heads == 0
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        self.query = nn.Linear(hidden_size, hidden_size)
        self.key = nn.Linear(hidden_size, hidden_size)
        self.value = nn.Linear(hidden_size, hidden_size)
        self.output = nn.Linear(hidden_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        batch_size, seq_len, _ = x.size()
        
        # 计算Q, K, V
        Q = self.query(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        
        # 计算注意力分数
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # 应用掩码
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # 计算注意力权重
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # 加权求和
        context = torch.matmul(attention_weights, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, seq_len, self.hidden_size)
        
        # 输出投影
        output = self.output(context)
        
        # 全局平均池化
        if mask is not None:
            mask_expanded = mask.squeeze().unsqueeze(-1).float()
            output = output * mask_expanded
            output = output.sum(dim=1) / mask_expanded.sum(dim=1)
        else:
            output = output.mean(dim=1)
        
        return output