"""
PyTorch模型定义
包含BiLSTM+Attention、LSTM和MLP三种模型
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from .attention import AttentionLayer, MultiHeadAttention


class BiLSTMAttentionClassifier(nn.Module):
    """
    双向LSTM + 注意力机制分类器
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 100, 
                 hidden_size: int = 100, num_classes: int = 2,
                 dropout: float = 0.5, pretrained_embeddings=None):
        super(BiLSTMAttentionClassifier, self).__init__()
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
            self.embedding.weight.requires_grad = False  # 冻结预训练词向量
        
        # 双向LSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True, 
                           bidirectional=True, dropout=dropout if hidden_size > 1 else 0)
        
        # 注意力层
        self.attention = AttentionLayer(hidden_size * 2)  # 双向LSTM输出维度翻倍
        
        # 分类层
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 2, 100)
        self.fc2 = nn.Linear(100, num_classes)
        
        # 权重初始化
        self._init_weights()
    
    def _init_weights(self):
        """初始化权重"""
        for name, param in self.named_parameters():
            if 'embedding' in name:
                continue  # 跳过嵌入层
            if 'weight' in name and len(param.shape) > 1:
                if 'lstm' in name:
                    nn.init.orthogonal_(param)
                else:
                    nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.constant_(param, 0)
        
    def forward(self, x, mask=None):
        # 嵌入
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # LSTM
        lstm_out, _ = self.lstm(embedded)  # (batch_size, seq_len, hidden_size * 2)
        
        # 注意力机制
        attended = self.attention(lstm_out, mask)  # (batch_size, hidden_size * 2)
        
        # 分类
        x = self.dropout(attended)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        
        return x


class LSTMClassifier(nn.Module):
    """
    LSTM分类器
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 100,
                 hidden_size: int = 100, num_classes: int = 2,
                 dropout: float = 0.5, pretrained_embeddings=None):
        super(LSTMClassifier, self).__init__()
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
            self.embedding.weight.requires_grad = False
        
        # 双向LSTM
        self.lstm = nn.LSTM(embedding_dim, hidden_size, batch_first=True,
                           bidirectional=True, dropout=dropout if hidden_size > 1 else 0)
        
        # 分类层
        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size * 2, 100)
        self.fc2 = nn.Linear(100, num_classes)
        
    def forward(self, x, mask=None):
        # 嵌入
        embedded = self.embedding(x)
        
        # LSTM - 只取最后一个时间步的输出
        lstm_out, (hidden, _) = self.lstm(embedded)
        
        # 使用最后的隐藏状态（双向拼接）
        # hidden: (2, batch_size, hidden_size) -> (batch_size, hidden_size * 2)
        final_hidden = torch.cat([hidden[0], hidden[1]], dim=1)
        
        # 分类
        x = self.dropout(final_hidden)
        x = torch.tanh(self.fc1(x))
        x = self.fc2(x)
        
        return x


class MLPClassifier(nn.Module):
    """
    多层感知机分类器
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 100,
                 hidden_size: int = 100, num_classes: int = 2,
                 dropout: float = 0.5, pretrained_embeddings=None):
        super(MLPClassifier, self).__init__()
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        if pretrained_embeddings is not None:
            self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
            self.embedding.weight.requires_grad = False
        
        # 全连接层
        self.fc1 = nn.Linear(embedding_dim, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.global_max_pool = nn.AdaptiveMaxPool1d(1)
        self.fc2 = nn.Linear(hidden_size, num_classes)
        
    def forward(self, x, mask=None):
        # 嵌入
        embedded = self.embedding(x)  # (batch_size, seq_len, embedding_dim)
        
        # 全连接层
        x = torch.tanh(self.fc1(embedded))  # (batch_size, seq_len, hidden_size)
        x = self.dropout(x)
        
        # 全局最大池化
        x = x.transpose(1, 2)  # (batch_size, hidden_size, seq_len)
        x = self.global_max_pool(x).squeeze(-1)  # (batch_size, hidden_size)
        
        # 输出层
        x = self.fc2(x)
        
        return x


class TransformerClassifier(nn.Module):
    """
    基于Transformer的分类器（额外提供）
    """
    
    def __init__(self, vocab_size: int, embedding_dim: int = 100,
                 hidden_size: int = 100, num_heads: int = 8,
                 num_classes: int = 2, dropout: float = 0.1,
                 pretrained_embeddings=None):
        super(TransformerClassifier, self).__init__()
        
        # 确保embedding_dim能被num_heads整除
        if embedding_dim % num_heads != 0:
            # 调整embedding_dim到最近的能被num_heads整除的数
            embedding_dim = ((embedding_dim // num_heads) + 1) * num_heads
            print(f"警告: embedding_dim调整为 {embedding_dim} 以适配 num_heads={num_heads}")
        
        self.embedding_dim = embedding_dim
        
        # 嵌入层
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # 如果有预训练词向量但维度不匹配，需要投影
        if pretrained_embeddings is not None:
            pretrained_dim = pretrained_embeddings.shape[1]
            if pretrained_dim != embedding_dim:
                # 创建投影层
                self.embedding_projection = nn.Linear(pretrained_dim, embedding_dim)
                # 使用原始维度的嵌入层
                temp_embedding = nn.Embedding(vocab_size, pretrained_dim, padding_idx=0)
                temp_embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
                temp_embedding.weight.requires_grad = False
                self.pretrained_embedding = temp_embedding
                self.use_projection = True
            else:
                self.embedding.weight.data.copy_(torch.from_numpy(pretrained_embeddings))
                self.embedding.weight.requires_grad = False
                self.use_projection = False
        else:
            self.use_projection = False
        
        # 位置编码
        self.pos_encoding = nn.Parameter(torch.randn(1000, embedding_dim))
        
        # Transformer编码器
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=num_heads, 
            dim_feedforward=hidden_size, dropout=dropout,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)
        
        # 分类层
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)
        
    def forward(self, x, mask=None):
        seq_len = x.size(1)
        
        # 嵌入 + 位置编码
        if self.use_projection:
            # 使用预训练嵌入 + 投影
            embedded = self.pretrained_embedding(x)
            embedded = self.embedding_projection(embedded)
        else:
            embedded = self.embedding(x)
            
        embedded = embedded + self.pos_encoding[:seq_len].unsqueeze(0)
        
        # 创建padding mask
        if mask is None:
            mask = (x != 0)
        
        # Transformer
        transformer_out = self.transformer(embedded, src_key_padding_mask=(mask == 0))
        
        # 全局平均池化
        mask_expanded = mask.unsqueeze(-1).float()
        pooled = (transformer_out * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1)
        
        # 分类
        output = self.dropout(pooled)
        output = self.fc(output)
        
        return output


def create_model(model_type: str, vocab_size: int, embedding_dim: int = 100,
                hidden_size: int = 100, num_classes: int = 2,
                dropout: float = 0.5, pretrained_embeddings=None):
    """
    模型工厂函数
    """
    model_type = model_type.lower()
    
    if model_type == 'bilstm_attention':
        return BiLSTMAttentionClassifier(
            vocab_size, embedding_dim, hidden_size, num_classes, dropout, pretrained_embeddings
        )
    elif model_type == 'lstm':
        return LSTMClassifier(
            vocab_size, embedding_dim, hidden_size, num_classes, dropout, pretrained_embeddings
        )
    elif model_type == 'mlp':
        return MLPClassifier(
            vocab_size, embedding_dim, hidden_size, num_classes, dropout, pretrained_embeddings
        )
    elif model_type == 'transformer':
        # 为Transformer选择合适的num_heads
        if embedding_dim % 8 == 0:
            num_heads = 8
        elif embedding_dim % 4 == 0:
            num_heads = 4
        elif embedding_dim % 2 == 0:
            num_heads = 2
        else:
            num_heads = 1
            
        return TransformerClassifier(
            vocab_size, embedding_dim, hidden_size, num_heads, num_classes, dropout, pretrained_embeddings
        )
    else:
        raise ValueError(f"不支持的模型类型: {model_type}")