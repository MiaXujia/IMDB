"""
PyTorch IMDB情感分析模型训练脚本
重构自原TensorFlow版本
"""
import os
import argparse
import torch
from pytorch_models.data_processor import IMDBDataProcessor, create_data_loaders
from pytorch_models.models import create_model
from pytorch_models.trainer import IMDBTrainer


def main():
    parser = argparse.ArgumentParser(description='IMDB情感分析模型训练')
    parser.add_argument('--model_type', type=str, default='bilstm_attention',
                       choices=['bilstm_attention', 'lstm', 'mlp', 'transformer'],
                       help='模型类型')
    parser.add_argument('--data_path', type=str, default='data/labeledTrainData.tsv',
                       help='训练数据路径')
    parser.add_argument('--glove_path', type=str, default='data/wxj/glove.6B.100d.txt',
                       help='GloVe词向量路径')
    parser.add_argument('--max_vocab_size', type=int, default=20000,
                       help='最大词汇表大小')
    parser.add_argument('--max_seq_length', type=int, default=1000,
                       help='最大序列长度')
    parser.add_argument('--embedding_dim', type=int, default=100,
                       help='词向量维度')
    parser.add_argument('--hidden_size', type=int, default=100,
                       help='隐藏层大小')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='批次大小')
    parser.add_argument('--epochs', type=int, default=10,
                       help='训练轮数')
    parser.add_argument('--lr', type=float, default=0.001,
                       help='学习率')
    parser.add_argument('--dropout', type=float, default=0.5,
                       help='Dropout率')
    parser.add_argument('--device', type=str, default=None,
                       help='设备 (cuda/cpu)')
    parser.add_argument('--save_model', type=str, default=None,
                       help='模型保存路径')
    
    args = parser.parse_args()
    
    # 设置设备
    if args.device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        device = args.device
    
    print(f"使用设备: {device}")
    print(f"模型类型: {args.model_type}")
    print("-" * 50)
    
    # 数据处理
    print("开始数据处理...")
    processor = IMDBDataProcessor(
        max_vocab_size=args.max_vocab_size,
        max_sequence_length=args.max_seq_length
    )
    
    # 检查GloVe文件是否存在
    glove_path = args.glove_path if os.path.exists(args.glove_path) else None
    if glove_path is None:
        print(f"警告: GloVe文件不存在 ({args.glove_path})，将使用随机初始化")
    
    X_train, X_val, y_train, y_val, embedding_matrix = processor.process_data(
        args.data_path, glove_path
    )
    
    # 创建数据加载器
    train_loader, val_loader = create_data_loaders(
        X_train, X_val, y_train, y_val, args.batch_size
    )
    
    print(f"词汇表大小: {processor.vocab_size}")
    print(f"训练样本数: {len(X_train)}")
    print(f"验证样本数: {len(X_val)}")
    print("-" * 50)
    
    # 创建模型
    print("创建模型...")
    model = create_model(
        model_type=args.model_type,
        vocab_size=processor.vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_classes=2,
        dropout=args.dropout,
        pretrained_embeddings=embedding_matrix
    )
    
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print("-" * 50)
    
    # 训练模型
    trainer = IMDBTrainer(model, device)
    
    print("开始训练...")
    results = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=args.epochs,
        lr=args.lr
    )
    
    print(f"训练完成！最佳验证准确率: {results['best_val_acc']:.4f}")
    
    # 评估模型
    print("\n在验证集上评估模型...")
    eval_results = trainer.evaluate(val_loader)
    
    # 绘制训练历史
    trainer.plot_training_history(f'{args.model_type}_training_history.png')
    
    # 保存模型
    if args.save_model:
        trainer.save_model(args.save_model)
    else:
        model_path = f'{args.model_type}_imdb_model.pth'
        trainer.save_model(model_path)
    
    # 保存处理器（用于后续预测）
    import pickle
    processor_path = f'{args.model_type}_processor.pkl'
    with open(processor_path, 'wb') as f:
        pickle.dump(processor, f)
    print(f"数据处理器已保存到: {processor_path}")
    
    print("\n训练完成！")


if __name__ == '__main__':
    main()