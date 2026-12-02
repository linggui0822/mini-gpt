# Mini-GPT

一个从 FineWeb 英文网页语料、Byte-level BPE 到 decoder-only Transformer 预训练的 PyTorch 项目。Mini-GPT V1 有 **29,676,544** 个独立参数、8 层、8 个注意力头、512 维隐藏状态和 512 Token 上下文。词表中的 8,192 个 Token 由 Pilot 语料学习，ID 0 用作显式文档边界。

## Base 002 实验

在单张 RTX 3090 Ti 上使用 BF16 autocast、FP32 参数、微批量 16 和梯度累积 4 次，训练 1 个 epoch，共 21,616 次优化器更新、708,280,832 个预测目标。训练更新阶段平均吞吐量为 192,082 Token/s。

| 评估数据 | Checkpoint Step | 预测目标数 | Cross Entropy | Perplexity |
|---|---:|---:|---:|---:|
| 最佳 Validation | 21,500 | 2,357,248 | 3.460980 | 31.848184 |
| 独立 Test | 21,500 | 2,370,560 | 3.423837 | 30.686929 |

![验证损失](artifacts/training/mini_gpt_v1_base_002/figures/validation_loss.png)

[训练报告](artifacts/training/mini_gpt_v1_base_002/training_report.md) · [超参数](artifacts/training/mini_gpt_v1_base_002/hyperparameters.md) · [固定提示词生成对比](artifacts/training/mini_gpt_v1_base_002/generation_comparison.md)

## 加载已评估的模型

使用 Python 3.11 和项目 requirements.txt 中的依赖。依照机器的 CUDA 环境安装 PyTorch。将 Release 中的 `mini-gpt-v1-best-step21500.pt` 下载到仓库根目录，随后在根目录运行：

```python
import torch
from model import MiniGPT
from tokenizer.config import load

tok = load()
model = MiniGPT().eval()
state = torch.load("mini-gpt-v1-best-step21500.pt", map_location="cpu", weights_only=True)
model.load_state_dict(state, strict=True)
prompt = "The future of artificial intelligence is"
ids = torch.tensor([tok.encode(prompt).ids])
with torch.inference_mode():
    logits, _ = model(ids)
    next_id = logits[0, -1].argmax().item()
print(tok.decode(ids[0].tolist() + [next_id]))
```

权重 SHA-256 为 `2d852ff97c134eb1a329698aab310fd89349a2cc8714e212190ede4251351da9`。Tokenizer SHA-256 为 `9ca5a4fac0c1000757674925b54606a1751bd0f574f86eeced009956816949a4`。模型仅经过英文网页语料预训练，可用于研究语言建模行为。

## 工程和数据来源

[精确及近似去重](data/deduplication/README.md) → [抽样与划分](data/sampling/README.md) → [BPE Tokenizer](tokenizer/README.md) → [Token Stream 与 DataLoader](data/pipeline/README.md) → [模型](model/README.md) → [训练](training/README.md)。

训练语料来自 Hugging Face 的 [FineWeb sample-10BT](https://huggingface.co/datasets/HuggingFaceFW/fineweb)，见 Penedo 等人的 *The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*。数据卡标注 ODC-By 1.0，另适用 Common Crawl 使用条款。仓库提供数据处理实现和训练好的 Tokenizer；原始数据可从上游获取。
