"""
推理脚本 - 使用训练好的 Belle 模型进行文本生成
支持命令行参数和交互式模式
"""
import argparse
import torch
import tiktoken
from model import TransformerLanguageModel, device


def load_model(checkpoint_path: str):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 模型检查点文件路径
    
    Returns:
        model: 加载好的模型
        encoding: tokenizer 编码器
        max_token_value: 最大 token 值
    """
    print(f"正在加载模型: {checkpoint_path}")
    
    # 加载检查点
    checkpoint = torch.load(checkpoint_path, map_location=device)
    max_token_value = checkpoint['max_token_value']
    
    # 初始化模型
    model = TransformerLanguageModel(max_token_value=max_token_value)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    # 初始化 tokenizer
    encoding = tiktoken.get_encoding("cl100k_base")
    
    print(f"✅ 模型加载成功!")
    print(f"   词汇表大小: {max_token_value}")
    print(f"   设备: {device}")
    
    return model, encoding, max_token_value


def generate_text(model, encoding, prompt: str, max_new_tokens: int = 100, temperature: float = 1.0):
    """
    生成文本
    
    Args:
        model: 训练好的模型
        encoding: tokenizer 编码器
        prompt: 输入提示
        max_new_tokens: 生成的最大 token 数量
        temperature: 温度参数 (控制随机性, 1.0 为默认)
    
    Returns:
        generated_text: 生成的文本
    """
    # 编码输入提示
    start_ids = encoding.encode(prompt)
    x = torch.tensor(start_ids, dtype=torch.long, device=device)[None, ...]
    
    # 生成文本
    with torch.no_grad():
        y = model.generate(x, max_new_tokens=max_new_tokens)
    
    # 解码输出
    generated_text = encoding.decode(y[0].tolist())
    
    return generated_text


def interactive_mode(model, encoding):
    """交互式对话模式"""
    print("\n" + "=" * 60)
    print("🤖 Belle 对话模型 - 交互式模式")
    print("=" * 60)
    print("提示: 输入 'quit' 或 'exit' 退出")
    print("格式: 指令: <你的问题>")
    print("示例: 指令: 翻译成英文: 你好世界")
    print("=" * 60)
    
    while True:
        try:
            # 获取用户输入
            user_input = input("\n👤 你: ").strip()
            
            # 检查退出命令
            if user_input.lower() in ['quit', 'exit', '退出', 'q']:
                print("👋 再见!")
                break
            
            if not user_input:
                print("⚠️ 请输入内容")
                continue
            
            # 如果用户没有添加 "指令:" 前缀，自动添加
            if not user_input.startswith("指令:"):
                user_input = f"指令: {user_input}\n回答:"
            
            # 生成回复
            print("🤖 模型: ", end="", flush=True)
            generated = generate_text(model, encoding, user_input, max_new_tokens=150)
            
            # 提取回答部分（去掉原始输入）
            response = generated[len(user_input):]
            
            # 截取到第一个换行符或句号（避免输出过长）
            if "\n\n" in response:
                response = response.split("\n\n")[0]
            
            print(response)
            
        except KeyboardInterrupt:
            print("\n\n👋 再见!")
            break
        except Exception as e:
            print(f"❌ 错误: {e}")


def main():
    parser = argparse.ArgumentParser(description='Belle 模型推理脚本')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='belle-model-ckpt.pt',
        help='模型检查点路径 (默认: belle-model-ckpt.pt)'
    )
    parser.add_argument(
        '--prompt',
        type=str,
        default=None,
        help='输入提示 (如果不提供，则进入交互模式)'
    )
    parser.add_argument(
        '--max_tokens',
        type=int,
        default=100,
        help='生成的最大 token 数量 (默认: 100)'
    )
    parser.add_argument(
        '--interactive',
        action='store_true',
        help='启动交互式模式'
    )
    
    args = parser.parse_args()
    
    # 加载模型
    model, encoding, max_token_value = load_model(args.checkpoint)
    
    # 判断运行模式
    if args.interactive or args.prompt is None:
        # 交互式模式
        interactive_mode(model, encoding)
    else:
        # 单次生成模式
        print("\n" + "=" * 60)
        print(f"📝 输入提示: {args.prompt}")
        print("=" * 60)
        
        generated = generate_text(model, encoding, args.prompt, max_new_tokens=args.max_tokens)
        
        print(f"\n🤖 生成结果:\n{generated}")
        print("=" * 60)


if __name__ == "__main__":
    main()
