# IMDB情感分析项目 - PyTorch版本

这是一个基于PyTorch的IMDB电影评论情感分析项目，适配Python 3.10环境。

## 项目特点

- **多种模型**: 提供BiLSTM+Attention、LSTM、MLP和Transformer四种模型
- **预训练词向量**: 支持GloVe词向量初始化
- **完整流程**: 包含数据处理、模型训练、评估和预测

## 项目结构

```
├── data/                          # 数据目录
│   ├── labeledTrainData.tsv      # IMDB训练数据
│   └── wxj/                      # GloVe词向量目录
├── pytorch_models/               # PyTorch模型包
│   ├── __init__.py
│   ├── data_processor.py         # 数据处理模块
│   ├── attention.py              # 注意力机制
│   ├── models.py                 # 模型定义
│   └── trainer.py                # 训练器
├── requirements.txt              # 依赖包
├── train_pytorch_models.py       # 完整训练脚本
├── quick_train.py                # 快速训练脚本
├── predict.py                    # 预测脚本
└── README.md                     # 项目说明
```

## 环境要求

- Python 3.10+
- PyTorch 2.0+
- 其他依赖见 requirements.txt

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

1. 确保 `data/labeledTrainData.tsv` 文件存在
2. （可选）下载GloVe词向量文件到 `data/wxj/glove.6B.100d.txt`

## 快速开始

### 1. 快速训练（检查是否能跑）

```bash
python quick_train.py
```

这将使用默认配置训练BiLSTM+Attention模型，适合快速测试。

### 2. 完整训练

```bash
# BiLSTM + Attention模型
python train_pytorch_models.py --model_type bilstm_attention --epochs 10

# LSTM模型
python train_pytorch_models.py --model_type lstm --epochs 10

# MLP模型
python train_pytorch_models.py --model_type mlp --epochs 10

# Transformer模型
python train_pytorch_models.py --model_type transformer --epochs 10
```

### 3. 模型预测

```bash
# 交互式预测
python predict.py --model_path bilstm_attention_model.pth --processor_path bilstm_attention_processor.pkl --interactive

# 单次预测
python predict.py --model_path bilstm_attention_model.pth --processor_path bilstm_attention_processor.pkl --text "This movie is fantastic!"
```

## 模型说明

### 1. BiLSTM + Attention
- 双向LSTM捕获序列信息
- 注意力机制聚焦重要词汇
- 适合长文本情感分析

### 2. LSTM
- 双向LSTM处理序列
- 使用最后隐藏状态分类
- 平衡性能和复杂度

### 3. MLP
- 词嵌入 + 全连接层
- 全局最大池化
- 简单快速的基线模型

### 4. Transformer
- 自注意力机制
- 位置编码
- 现代深度学习架构

## 训练参数

主要参数说明：

- `--model_type`: 模型类型 (bilstm_attention/lstm/mlp/transformer)
- `--epochs`: 训练轮数 (默认10)
- `--batch_size`: 批次大小 (默认32)
- `--lr`: 学习率 (默认0.001)
- `--max_vocab_size`: 最大词汇表大小 (默认20000)
- `--max_seq_length`: 最大序列长度 (默认1000)

## 性能优化

1. **GPU加速**: 自动检测并使用CUDA
2. **批处理**: 支持批量训练和预测
3. **词向量**: 使用预训练GloVe词向量
4. **学习率调度**: 自适应学习率调整
5. **早停机制**: 防止过拟合

## 常见问题

### Q: GloVe文件不存在怎么办？
A: 程序会自动使用随机初始化，或从以下地址下载：
- https://nlp.stanford.edu/projects/glove/

### Q: 内存不足怎么办？
A: 可以减少 `batch_size` 或 `max_seq_length` 参数

### Q: 训练速度慢怎么办？
A: 确保安装了CUDA版本的PyTorch，或减少 `epochs` 和 `max_seq_length`

## 扩展功能

- 支持自定义数据集
- 可添加更多模型架构
- 支持模型集成
- 可扩展到多分类任务

## 项目说明

情感分析（Sentiment analysis）是自然语言处理（NLP）领域的一个任务，又称倾向性分析，意见抽取（Opinion extraction），
意见挖掘（Opinion mining），情感挖掘（Sentiment mining），主观分析（Subjectivity analysis）等，它是对带有情感色彩的主观性文本进行
分析、处理、归纳和推理的过程，如从电影评论中分析用户对电影的评价（positive、negative），从商品评论文本中分析用户对商品的"价格、大小、
重量、易用性"等属性的情感倾向。
