"""
Belle 数据集训练脚本
使用 Belle_open_source_0.5M.json 对话数据训练 Transformer 语言模型
"""
import torch
import torch.nn as nn
from model import (
    TransformerLanguageModel,
    batch_size,
    context_length,
    d_model,
    num_blocks,
    num_heads,
    learning_rate,
    dropout,
    max_iters,
    eval_interval,
    eval_iters,
    device,
)
from data_loader import load_belle_dataset, get_batch


# 加载 Belle 数据集
print("=" * 60)
print("开始加载 Belle 对话数据集...")
print("=" * 60)

train_data, val_data, max_token_value, encoding = load_belle_dataset(
    file_path='data/Belle_open_source_0.5M.json',
    train_split=0.8,
    device=device
)


# 初始化模型
print("\n" + "=" * 60)
print("初始化 Transformer 语言模型...")
print("=" * 60)
print(f"词汇表大小: {max_token_value}")
print(f"模型维度 (d_model): {d_model}")
print(f"Transformer 块数量: {num_blocks}")
print(f"注意力头数量: {num_heads}")
print(f"上下文长度: {context_length}")
print(f"设备: {device}")

model = TransformerLanguageModel(max_token_value=max_token_value)
model = model.to(device)

# 计算模型参数量
num_params = sum(p.numel() for p in model.parameters())
print(f"模型总参数量: {num_params:,}")
print("=" * 60)


# 定义损失估计函数
@torch.no_grad()
def estimate_loss():
    """评估训练集和验证集的损失"""
    out = {}
    model.eval()
    for split in ['train', 'valid']:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x_batch, y_batch = get_batch(
                split=split,
                train_data=train_data,
                val_data=val_data,
                batch_size=batch_size,
                context_length=context_length,
                device=device
            )
            logits, loss = model(x_batch, y_batch)
            losses[k] = loss.item()
        out[split] = losses.mean()
    model.train()
    return out


# 开始训练
print("\n" + "=" * 60)
print("开始训练...")
print("=" * 60)
print(f"总训练步数: {max_iters}")
print(f"学习率: {learning_rate}")
print(f"批次大小: {batch_size}")
print(f"评估间隔: {eval_interval}")
print("=" * 60)

# 使用 AdamW 优化器
optimizer = torch.optim.AdamW(params=model.parameters(), lr=learning_rate)
tracked_losses = []

for step in range(max_iters):
    # 定期评估
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss()
        tracked_losses.append(losses)
        print(
            f'Step: {step:4d} | '
            f'Training Loss: {losses["train"].item():.3f} | '
            f'Validation Loss: {losses["valid"].item():.3f}'
        )
    
    # 训练步骤
    xb, yb = get_batch(
        split='train',
        train_data=train_data,
        val_data=val_data,
        batch_size=batch_size,
        context_length=context_length,
        device=device
    )
    logits, loss = model(xb, yb)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()

# 保存模型
print("\n" + "=" * 60)
print("训练完成！保存模型...")
print("=" * 60)

checkpoint_path = 'belle-model-ckpt.pt'
torch.save({
    'model_state_dict': model.state_dict(),
    'max_token_value': max_token_value,
    'optimizer_state_dict': optimizer.state_dict(),
    'tracked_losses': tracked_losses,
}, checkpoint_path)

print(f"✅ 模型已保存到: {checkpoint_path}")
print(f"✅ 最终训练损失: {tracked_losses[-1]['train'].item():.3f}")
print(f"✅ 最终验证损失: {tracked_losses[-1]['valid'].item():.3f}")
print("=" * 60)


# 快速测试生成
print("\n" + "=" * 60)
print("测试文本生成...")
print("=" * 60)

model.eval()
test_prompts = [
    "指令: 翻译成英文: 你好",
    "指令: 介绍一下中国",
    "指令: 写一首诗"
]

for prompt in test_prompts:
    print(f"\n输入提示: {prompt}")
    start_ids = encoding.encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    y = model.generate(x, max_new_tokens=50)
    generated_text = encoding.decode(y[0].tolist())
    print(f"生成结果: {generated_text}")
    print("-" * 60)

print("\n🎉 训练脚本执行完成！")
