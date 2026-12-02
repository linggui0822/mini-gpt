# Mini-GPT V1

在项目根目录使用 Python 3.11 和 PyTorch。MiniGPT 实现 8 层 decoder-only Transformer，接受长整型 [B,T] 输入，1 ≤ T ≤ 512。config.py 固定基线配置，gpt.py 实现嵌入、初始化、堆叠、共享输出投影和损失。

第 t 个位置的状态是词嵌入加可学习的绝对位置嵌入。attention.py 对隐藏状态联合投影为 Q/K/V，再将各自的 512 维分成 8 个 64 维头。reference 路径计算 QKᵀ/√64，屏蔽上三角未来位置，softmax 后乘 V；默认 sdpa 路径使用 PyTorch 因果 SDPA。两条路径复用投影。各头拼回 512 维，再做输出投影。feedforward.py 对每个位置执行 512 → 2048 → GELU → 512。block.py 在两个子层前各执行 LayerNorm，并把各子层输出加回残差。最后一次 LayerNorm 之后，使用与词嵌入相同的 Parameter 产生 8192 维 logits。

固定种子 42，普通权重采用标准差 0.02 的正态初始化，两个残差分支的输出投影标准差为 0.005，bias 为 0，LayerNorm 权重为 1。共享权重仅初始化一次。独立参数合计 29,676,544。提供 targets 时直接对同位置 logits 和 targets 计算交叉熵，使用 DataLoader 提供的偏移目标，EOS 0 参与损失。

~~~python
from model import MiniGPT
from data.pipeline.dataloader import make_loader

x, y = next(iter(make_loader("Pilot", batch_size=1)))
model = MiniGPT()
logits, loss = model(x, y)
loss.backward()
~~~

~~~bash
python -m unittest -v model.tests.test_model
python -m model.inspect_model
python -m model.verify
~~~

inspect_model.py 写出 config.json 和 architecture_report.json；verify.py 运行单元测试和 Pilot 真批次前反向校验，并向 artifacts/model/mini_gpt_v1/ 写入 verification_report.json。测试覆盖动态形状、梯度、因果性、两条注意力路径、权重共享、损失、序列化、参数量和输入边界。GPU 计时采用同步墙钟时间，单批结果包含首次调用开销。验证过程的参数 SHA-256 在开始和结束时核对。
