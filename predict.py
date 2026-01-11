"""
IMDB情感分析预测脚本
"""
import argparse
import pickle
import torch
from pytorch_models.models import create_model
from pytorch_models.trainer import predict_text


def main():
    parser = argparse.ArgumentParser(description='IMDB情感分析预测')
    parser.add_argument('--model_path', type=str, required=True,
                       help='模型文件路径')
    parser.add_argument('--processor_path', type=str, required=True,
                       help='数据处理器文件路径')
    parser.add_argument('--text', type=str, default=None,
                       help='要预测的文本')
    parser.add_argument('--interactive', action='store_true',
                       help='交互式预测模式')
    
    args = parser.parse_args()
    
    # 加载数据处理器
    print("加载数据处理器...")
    with open(args.processor_path, 'rb') as f:
        processor = pickle.load(f)
    
    # 加载模型
    print("加载模型...")
    checkpoint = torch.load(args.model_path, map_location='cpu')
    
    # 根据保存的模型类型创建模型
    model_class = checkpoint.get('model_class', 'BiLSTMAttentionClassifier')
    
    if 'BiLSTM' in model_class:
        model_type = 'bilstm_attention'
    elif 'LSTM' in model_class:
        model_type = 'lstm'
    elif 'MLP' in model_class:
        model_type = 'mlp'
    elif 'Transformer' in model_class:
        model_type = 'transformer'
    else:
        model_type = 'bilstm_attention'  # 默认
    
    model = create_model(
        model_type=model_type,
        vocab_size=processor.vocab_size,
        embedding_dim=100,
        hidden_size=100,
        num_classes=2,
        dropout=0.5
    )
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    
    print(f"模型加载完成，使用设备: {device}")
    print("-" * 50)
    
    def predict_and_show(text):
        """预测并显示结果"""
        prediction, confidence = predict_text(model, text, processor, device)
        
        sentiment = "正面" if prediction == 1 else "负面"
        print(f"文本: {text[:100]}{'...' if len(text) > 100 else ''}")
        print(f"预测结果: {sentiment}")
        print(f"置信度: {confidence:.4f}")
        print("-" * 50)
    
    if args.interactive:
        # 交互式模式
        print("进入交互式预测模式，输入 'quit' 退出")
        while True:
            text = input("\n请输入要预测的文本: ").strip()
            if text.lower() == 'quit':
                break
            if text:
                predict_and_show(text)
    
    elif args.text:
        # 单次预测
        predict_and_show(args.text)
    
    else:
        # 示例预测
        examples = [
            "This movie is absolutely fantastic! I loved every minute of it.",
            "Terrible film, waste of time and money. Very disappointing.",
            "The movie was okay, nothing special but not bad either.",
            "Outstanding performance by the actors, brilliant cinematography!",
            "Boring and predictable plot, couldn't wait for it to end."
        ]
        
        print("示例预测:")
        for text in examples:
            predict_and_show(text)


if __name__ == '__main__':
    main()