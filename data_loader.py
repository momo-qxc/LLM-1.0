"""
Belle 数据集加载器
用于加载和处理 Belle_open_source_0.5M.json 格式的对话数据
"""
import json
import torch
import tiktoken
from typing import Tuple


def load_belle_dataset(
    file_path: str,
    train_split: float = 0.8,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """
    加载 Belle 数据集并进行预处理
    
    Args:
        file_path: Belle JSON 文件路径
        train_split: 训练集比例 (默认 0.8)
        device: 设备 ('cuda' 或 'cpu')
    
    Returns:
        train_data: 训练集 tensor
        val_data: 验证集 tensor
        max_token_value: 最大 token 值
    """
    print(f"正在加载 Belle 数据集: {file_path}")
    
    # 读取 JSONL 数据（每行一个JSON对象）
    belle_data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if line:  # 跳过空行
                belle_data.append(json.loads(line))
    
    print(f"加载了 {len(belle_data)} 条数据")
    
    # 格式化数据为对话格式
    formatted_texts = []
    for item in belle_data:
        instruction = item.get('instruction', '').strip()
        input_text = item.get('input', '').strip()
        output = item.get('output', '').strip()
        
        # 构建训练文本
        if input_text:
            # 如果有 input 字段
            formatted = f"指令: {instruction}\n输入: {input_text}\n回答: {output}"
        else:
            # 如果没有 input 字段
            formatted = f"指令: {instruction}\n回答: {output}"
        
        formatted_texts.append(formatted)
    
    # 合并所有文本
    full_text = "\n\n".join(formatted_texts)
    print(f"总文本长度: {len(full_text)} 字符")
    
    # 使用 TikToken 分词 (与 GPT-3 相同)
    print("正在进行分词...")
    encoding = tiktoken.get_encoding("cl100k_base")
    tokenized_text = encoding.encode(full_text)
    print(f"分词后 token 数量: {len(tokenized_text)}")
    
    # 获取最大 token 值
    max_token_value = max(tokenized_text) + 1
    print(f"最大 token 值: {max_token_value}")
    
    # 转换为 tensor
    tokenized_text = torch.tensor(tokenized_text, dtype=torch.long, device=device)
    
    # 分割训练集和验证集
    split_idx = int(len(tokenized_text) * train_split)
    train_data = tokenized_text[:split_idx]
    val_data = tokenized_text[split_idx:]
    
    print(f"训练集大小: {len(train_data)} tokens")
    print(f"验证集大小: {len(val_data)} tokens")
    print("-" * 50)
    
    return train_data, val_data, max_token_value, encoding


def get_batch(
    split: str,
    train_data: torch.Tensor,
    val_data: torch.Tensor,
    batch_size: int,
    context_length: int,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    获取一个训练批次
    
    Args:
        split: 'train' 或 'valid'
        train_data: 训练数据 tensor
        val_data: 验证数据 tensor
        batch_size: 批次大小
        context_length: 上下文长度
        device: 设备
    
    Returns:
        x: 输入 tensor (batch_size, context_length)
        y: 目标 tensor (batch_size, context_length)
    """
    data = train_data if split == 'train' else val_data
    
    # 随机选择起始位置
    idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
    
    # 构建输入和目标序列
    x = torch.stack([data[idx:idx + context_length] for idx in idxs]).to(device)
    y = torch.stack([data[idx + 1:idx + context_length + 1] for idx in idxs]).to(device)
    
    return x, y


if __name__ == "__main__":
    # 测试代码
    print("测试 Belle 数据加载器...")
    train, val, max_tok, enc = load_belle_dataset('data/Belle_open_source_0.5M.json')
    print(f"\n✅ 数据加载成功!")
    print(f"   训练集: {len(train)} tokens")
    print(f"   验证集: {len(val)} tokens")
    print(f"   最大token值: {max_tok}")
    
    # 测试批次生成
    x_batch, y_batch = get_batch('train', train, val, batch_size=4, context_length=16)
    print(f"\n✅ 批次生成成功!")
    print(f"   输入批次形状: {x_batch.shape}")
    print(f"   目标批次形状: {y_batch.shape}")
