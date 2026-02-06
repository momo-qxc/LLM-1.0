# 手写 Transformer 学习项目

这是一个从 0 手写 Transformer 语言模型的学习型项目，核心目标是通过最少的依赖和尽量直白的实现方式，帮助理解「自注意力 → 多头注意力 → Transformer Block → 语言模型训练/推理」的完整链路。项目包含：
- 主线实现（根目录）：一个简化版 Transformer 语言模型 + Belle 对话数据集训练 + 推理脚本
- 分支示例：Sci-Fi 小样本训练 demo、GPT-2 微调示例、Llama-3 微调说明
- 我训练的模型位置：https://huggingface.co/aaawangge/llm-1.0/tree/main
- 数据集：https://huggingface.co/BelleGroup/train_0.5M_CN
> 说明：项目中的中文注释在某些环境可能显示乱码，但代码逻辑不受影响。

---

## 目录结构与模块说明

### 根目录（主线：手写 Transformer）
- `model.py`  
  核心模型实现文件，包含以下模块：
  - `FeedForward`：前馈网络（MLP），结构为 `Linear -> ReLU -> Linear -> Dropout`，扩展维度 4× 后再回到 `d_model`。
  - `Attention`：单头缩放点积注意力（scaled dot-product attention），包含 `Q/K/V` 线性层与因果掩码（`tril`），保证自回归。
  - `MultiHeadAttention`：多头注意力，将多个 `Attention` 头拼接后投影回 `d_model`。
  - `TransformerBlock`：标准 Transformer Block（Pre-LN 结构）：`LayerNorm -> MHA -> 残差`，`LayerNorm -> FFN -> 残差`。
  - `TransformerLanguageModel`：完整语言模型。
    - 词嵌入 + 正弦位置编码（sin/cos）。
    - 多层 Transformer Block + 最终 LayerNorm。
    - 输出线性层映射到词表大小。
    - `forward` 支持训练损失计算。
    - `generate` 使用 multinomial 采样逐 token 生成。

- `data_loader.py`  
  Belle 对话数据集加载与预处理：
  - 读取 JSONL 格式（每行一个 JSON）。
  - 按 `instruction / input / output` 拼成统一训练文本。
  - 使用 `tiktoken` 的 `cl100k_base` 编码。
  - 生成训练集与验证集张量，并返回最大 token 值与编码器。
  - `get_batch`：随机采样 batch，构造输入/目标序列。

- `train_belle.py`  
  训练脚本（使用 `data_loader.py` + `model.py`）：
  - 加载 Belle 数据集。
  - 初始化 `TransformerLanguageModel`。
  - AdamW 优化器训练，定期评估训练/验证损失。
  - 保存 checkpoint（`belle-model-ckpt.pt`）。
  - 训练结束后做简短生成测试。

- `inference.py`  
  推理脚本：
  - 从 checkpoint 加载模型与 `max_token_value`。
  - 支持命令行参数：`--checkpoint`、`--prompt`、`--max_tokens`、`--interactive`。
  - 交互式模式下可持续对话式输入。

- `step-by-step.ipynb`  
  手把手推导与实验用的 Notebook，适合逐步理解实现细节。

### 数据与资源
- `data/`  
  训练数据与示例文本（如 `Belle_open_source_0.5M.json`、`sales_textbook.txt`）。
- `resources/`  
  注意力可视化与位置编码相关示意图。

### 模型与 checkpoint
- `belle-model-ckpt.pt` / `model-ckpt.pt`  
  训练保存的模型权重文件。
- `model/`  
  用于存放训练输出或 demo 中保存的模型文件。

---

## 子目录说明（额外示例）

### `scifi-demo/`
一个独立的小型 demo，用科幻小说文本做训练/微调：
- `model.py`：与主线类似的简化模型实现。
- `train-scifi.py`：训练脚本，读取 `data/scifi.txt`。
- `finetune-scifi.py` / `inference-scifi.py`：微调与推理示例脚本。
- `tools_download.py`：数据集下载与预处理工具脚本。
- `show-parameters.py`：参数统计/可视化辅助脚本。
- `data/scifi.txt`：训练文本。
- `README.md`：该 demo 的说明。

### `GPT2/`
使用 HuggingFace Transformers 微调 GPT-2 的示例：
- `finetune-gpt2.py`：微调脚本。
- `inference-gpt2.py`：推理脚本。
- `mental_health_data.txt`：示例小数据集。
- `README.md`：操作说明与依赖。

### `llama-3/`
Llama-3 中文微调说明与脚本入口：
- `finetune-llama-3.py`：微调脚本。
- `README.md`：依赖安装与注意事项（推荐 unsloth）。

---

## 快速开始（主线）

1) 准备数据  
将 Belle 数据集放入 `data/Belle_open_source_0.5M.json`。

2) 安装依赖  
```bash
pip install torch tiktoken
```

3) 训练  
```bash
python train_belle.py
```

4) 推理  
```bash
python inference.py --checkpoint belle-model-ckpt.pt --prompt "指令: 翻译成英文 你好"
```

---

## 代码学习重点
- 从 `Attention` 里理解 causal mask 与 scaled dot-product。
- 从 `MultiHeadAttention` 理解多头并行与拼接投影。
- `TransformerBlock` 的 Pre-LN 结构与残差连接。
- `TransformerLanguageModel` 中位置编码的构造方式。
- `generate` 的自回归采样流程。

---

## 注意事项
- 本项目以教学为目的，未做工程级别优化。
- 训练需要较大显存，建议使用 GPU。
- 文件中有大量注释，若出现乱码，可用支持 UTF-8/GBK 的编辑器打开。
