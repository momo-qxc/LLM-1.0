import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import requests
import tiktoken
import pandas as pd
import numpy as np
import math

from torch.nn.functional import layer_norm

# 初始化分词器
encoding = tiktoken.get_encoding("cl100k_base")

# 获取数据
if not os.path.exists('sales_textbook.txt'):
    url = 'https://huggingface.co/datasets/goendalf666/sales-textbook_for_convincing_and_selling/resolve/main/sales_textbook.txt?download=true'
    with open('sales_textbook.txt', 'wb') as f:
        f.write(requests.get(url).content)

with open('sales_textbook.txt', 'r') as f:
    text = f.read()

# 文本token化
tokenized_text = encoding.encode(text)
tokenized_text = torch.tensor(tokenized_text, dtype=torch.long)  # 转换为张量
max_token_value = tokenized_text.max().item()

# 划分训练集和验证集
train_idx = int(0.8 * len(tokenized_text))  # 修复变量名拼写错误（idex → idx）
train_data = tokenized_text[:train_idx]
valid_data = tokenized_text[train_idx:]

# 超参数（新增num_heads，修复d_model与num_heads的整除关系）
context_length = 16  # 上下文长度
d_model = 64         # 模型维度
num_heads = 4        # 注意力头数（64%8=0，满足整除要求）
batch_size = 4       # 批次大小

# 构建批次数据（修复y_batch的语法错误）
data = train_data
idxs = torch.randint(low=0, high=len(data) - context_length, size=(batch_size,))
x_batch = torch.stack([data[idx:idx+context_length] for idx in idxs])
y_batch = torch.stack([data[idx+1:idx+context_length+1] for idx in idxs])  # 修复：去掉多余括号

# 数据可视化验证
# print("第一个样本的token序列：")
# print(pd.DataFrame(x_batch[0].numpy()))
# print("第一个样本的还原文本：")
# print(encoding.decode(x_batch[0].numpy()))

# 定义输入嵌入层
input_embedding_lookup_table = nn.Embedding(max_token_value + 1, d_model)
x_batch_embedding = input_embedding_lookup_table(x_batch)
y_batch_embedding = input_embedding_lookup_table(y_batch)

# 生成位置编码（修复批次维度扩展逻辑，适配任意batch_size）
position_encoding_lookup_table = torch.zeros(context_length, d_model)
position = torch.arange(0, context_length, dtype=torch.float).unsqueeze(1)
div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
position_encoding_lookup_table[:, 0::2] = torch.sin(position * div_term)
position_encoding_lookup_table[:, 1::2] = torch.cos(position * div_term)
# 修复：不硬编码batch_size，用x_batch_embedding的批次维度动态扩展
position_encoding_lookup_table = position_encoding_lookup_table.unsqueeze(0).expand(x_batch_embedding.shape[0], -1, -1)

# 输入嵌入 + 位置编码
x = x_batch_embedding + position_encoding_lookup_table
y = y_batch_embedding + position_encoding_lookup_table
# print("添加位置编码后的输入形状：", x.shape)
# print(pd.DataFrame(x[0].detach().numpy()))

# 定义Q、K、V投影层
Wq = nn.Linear(d_model, d_model)
Wk = nn.Linear(d_model, d_model)
Wv = nn.Linear(d_model, d_model)

# 计算Q、K、V
Q = Wq(x)
K = Wk(x)
V = Wv(x)
# print("Q/K/V形状：", Q.shape, K.shape, V.shape)

# 多头拆分（现在num_heads已定义，可正常运行）
Q = Q.view(batch_size, context_length, num_heads, d_model // num_heads).permute(0, 2, 1, 3)
K = K.view(batch_size, context_length, num_heads, d_model // num_heads).permute(0, 2, 1, 3)
V = V.view(batch_size, context_length, num_heads, d_model // num_heads).permute(0, 2, 1, 3)
# print("多头拆分后的Q形状：", Q.shape)  # 输出：torch.Size([4, 8, 16, 8])

output = Q @ K.transpose(-2, -1) / math.sqrt(d_model // num_heads)

# 应用掩码
mask = torch.triu(torch.ones(context_length, context_length), diagonal=1).bool()
output = output.masked_fill(mask, 0)

# 应用softmax
attention_score = F.softmax(output, dim=-1)

# 应用注意力V
A = attention_score @ V
# print("A形状：", A.shape)

# 合并
A = A.permute(0, 2, 1, 3).reshape(batch_size, context_length, d_model)
# print("A形状：", A.shape)
Wo = nn.Linear(d_model, d_model)
output = Wo(A)
# print("output形状：", output.shape)

# 多头注意力机制已完成
# 引用残差连接
output = output + x

# 层归一化
# 1. 定义层对象
layer_norm = nn.LayerNorm(d_model)
# 2. 应用并把结果存到另一个变量
ln_output = layer_norm(output)

# 应用前馈网络
output = nn.Linear(d_model, d_model * 4)(ln_output)
output = nn.ReLU()(output)
output = nn.Linear(d_model * 4, d_model)(output)

# 第二次残差连接
output = output + ln_output

# 第二次层归一化
output = layer_norm(output)

# 建立线性变换层
output = nn.Linear(d_model, max_token_value+1)(output)
# print("output形状：", output.shape) # 输出: torch.Size([4, 16,  max_token_value+1])

logits = F.softmax(output, dim=-1)
predicted_index = torch.argmax(logits[0,0]).item()
predicted_text = encoding.decode([predicted_index])
# 打印第一个样本的输入文本（模型就是基于这个预测的）
print("模型的输入（上文）：", encoding.decode(x_batch[0].numpy()))
print("模型预测的下一个词：", predicted_text)