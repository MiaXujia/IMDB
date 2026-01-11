"""
IMDB数据预处理模块
重构自原TensorFlow版本，适配PyTorch
"""
import pandas as pd
import numpy as np
import re
import os
from bs4 import BeautifulSoup
from collections import Counter
from typing import Dict, List, Tuple, Optional
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split


class IMDBDataProcessor:
    """IMDB数据处理器"""
    
    def __init__(self, max_vocab_size: int = 20000, max_sequence_length: int = 1000):
        self.max_vocab_size = max_vocab_size
        self.max_sequence_length = max_sequence_length
        self.word_to_idx = {}
        self.idx_to_word = {}
        self.vocab_size = 0
        
    def clean_text(self, text: str) -> str:
        """清理文本数据"""
        text = re.sub(r"\\", "", text)
        text = re.sub(r"\'", "", text)
        text = re.sub(r"\"", "", text)
        return text.strip().lower()
    
    def build_vocabulary(self, texts: List[str]) -> None:
        """构建词汇表"""
        word_counts = Counter()
        for text in texts:
            words = text.split()
            word_counts.update(words)
        
        # 保留最常见的词汇
        most_common = word_counts.most_common(self.max_vocab_size - 2)  # 为PAD和UNK预留位置
        
        # 构建词汇映射
        self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
        
        for idx, (word, _) in enumerate(most_common, 2):
            self.word_to_idx[word] = idx
            self.idx_to_word[idx] = word
            
        self.vocab_size = len(self.word_to_idx)
        print(f"词汇表大小: {self.vocab_size}")
    
    def text_to_sequence(self, text: str) -> List[int]:
        """将文本转换为序列"""
        words = text.split()
        sequence = []
        for word in words:
            idx = self.word_to_idx.get(word, 1)  # 1是UNK的索引
            sequence.append(idx)
        return sequence
    
    def pad_sequences(self, sequences: List[List[int]]) -> np.ndarray:
        """填充序列到固定长度"""
        padded = np.zeros((len(sequences), self.max_sequence_length), dtype=np.int32)
        for i, seq in enumerate(sequences):
            length = min(len(seq), self.max_sequence_length)
            padded[i, :length] = seq[:length]
        return padded
    
    def load_glove_embeddings(self, glove_path: str, embedding_dim: int = 100) -> np.ndarray:
        """加载GloVe词向量"""
        embeddings_index = {}
        
        if os.path.exists(glove_path):
            with open(glove_path, 'r', encoding='utf-8') as f:
                for line in f:
                    values = line.split()
                    word = values[0]
                    coefs = np.asarray(values[1:], dtype='float32')
                    embeddings_index[word] = coefs
            print(f'加载了 {len(embeddings_index)} 个词向量')
        else:
            print(f"GloVe文件不存在: {glove_path}")
            print("将使用随机初始化的词向量")
        
        # 创建嵌入矩阵
        embedding_matrix = np.random.normal(0, 0.1, (self.vocab_size, embedding_dim))
        
        for word, idx in self.word_to_idx.items():
            embedding_vector = embeddings_index.get(word)
            if embedding_vector is not None:
                embedding_matrix[idx] = embedding_vector
        
        return embedding_matrix.astype(np.float32)
    
    def process_data(self, data_path: str, glove_path: Optional[str] = None, 
                    test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """处理IMDB数据"""
        # 读取数据
        print("正在读取数据...")
        data = pd.read_csv(data_path, sep='\t')
        print(f"数据形状: {data.shape}")
        
        # 处理文本和标签
        texts = []
        labels = []
        
        for idx in range(len(data)):
            # 使用BeautifulSoup清理HTML标签
            soup = BeautifulSoup(data.iloc[idx]['review'], "lxml")
            clean_text = self.clean_text(soup.get_text())
            texts.append(clean_text)
            labels.append(data.iloc[idx]['sentiment'])
        
        print(f"处理了 {len(texts)} 条评论")
        
        # 构建词汇表
        self.build_vocabulary(texts)
        
        # 转换为序列
        sequences = [self.text_to_sequence(text) for text in texts]
        X = self.pad_sequences(sequences)
        y = np.array(labels)
        
        # 划分训练集和验证集
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"训练集大小: {X_train.shape}")
        print(f"验证集大小: {X_val.shape}")
        print(f"正样本比例 - 训练集: {y_train.mean():.3f}, 验证集: {y_val.mean():.3f}")
        
        # 加载词向量
        embedding_matrix = None
        if glove_path:
            embedding_matrix = self.load_glove_embeddings(glove_path)
        
        return X_train, X_val, y_train, y_val, embedding_matrix


class IMDBDataset(Dataset):
    """PyTorch数据集类"""
    
    def __init__(self, sequences: np.ndarray, labels: np.ndarray):
        self.sequences = torch.LongTensor(sequences)
        self.labels = torch.LongTensor(labels)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]


def create_data_loaders(X_train: np.ndarray, X_val: np.ndarray, 
                       y_train: np.ndarray, y_val: np.ndarray,
                       batch_size: int = 32) -> Tuple[DataLoader, DataLoader]:
    """创建数据加载器"""
    train_dataset = IMDBDataset(X_train, y_train)
    val_dataset = IMDBDataset(X_val, y_val)
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    return train_loader, val_loader