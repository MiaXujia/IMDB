"""
简化版本 - 生成提交文件
直接使用你训练好的模型
"""
import pandas as pd
import numpy as np
import torch
import pickle
import os
from tqdm import tqdm
from bs4 import BeautifulSoup
from pytorch_models.models import create_model


def load_model_and_processor(model_path, processor_path):
    """加载模型和数据处理器"""
    print(f"加载模型: {model_path}")
    print(f"加载处理器: {processor_path}")
    
    # 检查文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not os.path.exists(processor_path):
        raise FileNotFoundError(f"处理器文件不存在: {processor_path}")
    
    # 加载处理器
    with open(processor_path, 'rb') as f:
        processor = pickle.load(f)
    
    # 加载模型
    checkpoint = torch.load(model_path, map_location='cpu')
    model_class = checkpoint.get('model_class', 'BiLSTMAttentionClassifier')
    
    # 根据模型类型创建模型
    if 'BiLSTM' in model_class or 'Attention' in model_class:
        model_type = 'bilstm_attention'
    elif 'LSTM' in model_class:
        model_type = 'lstm'
    elif 'MLP' in model_class:
        model_type = 'mlp'
    elif 'Transformer' in model_class:
        model_type = 'transformer'
    else:
        model_type = 'bilstm_attention'  # 默认
    
    print(f"检测到模型类型: {model_type}")
    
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
    
    return model, processor, model_type


def process_and_predict(model, processor, test_data_path, batch_size=32):
    """处理测试数据并预测"""
    print(f"读取测试数据: {test_data_path}")
    
    # 读取测试数据
    test_data = pd.read_csv(test_data_path, sep='\t')
    print(f"测试数据形状: {test_data.shape}")
    
    # 提取ID和文本
    ids = test_data['id'].tolist()
    reviews = test_data['review'].tolist()
    
    # 清理和处理文本
    print("处理文本数据...")
    processed_sequences = []
    
    for review in tqdm(reviews, desc="处理文本"):
        # 清理HTML标签
        soup = BeautifulSoup(review, "lxml")
        clean_text = processor.clean_text(soup.get_text())
        
        # 转换为序列
        sequence = processor.text_to_sequence(clean_text)
        processed_sequences.append(sequence)
    
    # 填充序列
    X_test = processor.pad_sequences(processed_sequences)
    print(f"处理完成，数据形状: {X_test.shape}")
    
    # 批量预测
    print("开始预测...")
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model.to(device)
    
    predictions = []
    probabilities = []
    
    with torch.no_grad():
        for i in tqdm(range(0, len(X_test), batch_size), desc="预测中"):
            batch_end = min(i + batch_size, len(X_test))
            batch_data = X_test[i:batch_end]
            
            # 转换为tensor
            batch_tensor = torch.LongTensor(batch_data).to(device)
            mask = (batch_tensor != 0).float()
            
            # 预测
            outputs = model(batch_tensor, mask)
            probs = torch.softmax(outputs, dim=1)
            preds = outputs.argmax(dim=1)
            
            # 收集结果
            predictions.extend(preds.cpu().numpy())
            probabilities.extend(probs.cpu().numpy())
    
    return ids, np.array(predictions), np.array(probabilities)


def save_submission(ids, predictions, probabilities, output_path, model_name):
    """保存提交文件"""
    print(f"保存提交文件: {output_path}")
    
    # 创建提交DataFrame
    submission_df = pd.DataFrame({
        'id': ids,
        'sentiment': predictions
    })
    
    # 保存CSV文件
    submission_df.to_csv(output_path, index=False, quoting=1)
    
    # 统计信息
    neg_count = (predictions == 0).sum()
    pos_count = (predictions == 1).sum()
    total = len(predictions)
    
    print(f"提交文件已保存: {output_path}")
    print(f"预测统计:")
    print(f"  总数: {total}")
    print(f"  负面 (0): {neg_count} ({neg_count/total:.3f})")
    print(f"  正面 (1): {pos_count} ({pos_count/total:.3f})")
    
    # 保存详细结果
    detailed_path = output_path.replace('.csv', '_detailed.csv')
    detailed_df = pd.DataFrame({
        'id': ids,
        'sentiment': predictions,
        'prob_negative': probabilities[:, 0],
        'prob_positive': probabilities[:, 1],
        'confidence': np.max(probabilities, axis=1)
    })
    detailed_df.to_csv(detailed_path, index=False)
    print(f"详细结果已保存: {detailed_path}")
    
    # 显示前几个结果
    print(f"\n前10个预测结果:")
    print(submission_df.head(10).to_string(index=False))
    
    return submission_df


def main():
    print("IMDB情感分析 - 生成提交文件")
    print("=" * 50)
    
    # 模型配置
    models_to_test = [
        {
            'name': 'transformer',
            'model_path': 'transformer_imdb_model.pth',
            'processor_path': 'transformer_processor.pkl'
        },
        {
            'name': 'bilstm_attention',
            'model_path': 'bilstm_attention_imdb_model.pth',
            'processor_path': 'bilstm_attention_processor.pkl'
        },
        {
        'name': 'mlp',
        'model_path': 'mlp_imdb_model.pth',
        'processor_path': 'mlp_processor.pkl'
        },
        {
        'name': 'lstm',
        'model_path': 'lstm_imdb_model.pth',
        'processor_path': 'lstm_processor.pkl'
        }
    ]
    
    test_data_path = 'data/testData.tsv'
    
    # 检查测试数据是否存在
    if not os.path.exists(test_data_path):
        print(f"错误: 测试数据文件不存在 - {test_data_path}")
        return
    
    # 对每个模型进行预测
    for model_config in models_to_test:
        model_name = model_config['name']
        model_path = model_config['model_path']
        processor_path = model_config['processor_path']
        
        print(f"\n处理模型: {model_name}")
        print("-" * 30)
        
        # 检查模型文件是否存在
        if not os.path.exists(model_path):
            print(f"跳过 {model_name}: 模型文件不存在 - {model_path}")
            continue
        if not os.path.exists(processor_path):
            print(f"跳过 {model_name}: 处理器文件不存在 - {processor_path}")
            continue
        
        try:
            # 加载模型
            model, processor, detected_type = load_model_and_processor(model_path, processor_path)
            
            # 预测
            ids, predictions, probabilities = process_and_predict(
                model, processor, test_data_path, batch_size=32
            )
            
            # 保存结果
            output_path = f'{model_name}_submission.csv'
            save_submission(ids, predictions, probabilities, output_path, model_name)
            
            print(f"✓ {model_name} 模型预测完成")
            
        except Exception as e:
            print(f"✗ {model_name} 模型预测失败: {e}")
            import traceback
            traceback.print_exc()
    
    print("\n" + "=" * 50)
    print("所有预测完成！")
    print("生成的文件:")
    
    # 列出生成的文件
    for model_config in models_to_test:
        model_name = model_config['name']
        submission_file = f'{model_name}_submission.csv'
        detailed_file = f'{model_name}_submission_detailed.csv'
        
        if os.path.exists(submission_file):
            print(f"  - {submission_file}")
        if os.path.exists(detailed_file):
            print(f"  - {detailed_file}")
    
    print("=" * 50)


if __name__ == '__main__':
    main()