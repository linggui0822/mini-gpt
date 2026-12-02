# Mini-GPT 预训练数据管道

项目根目录为 实验服务器 的 `mini-gpt/`。使用已有 .venv。输入来自 data/pretraining/fineweb/corpus 中的 train/{pilot,small,base}.parquet、validation.parquet、test.parquet。分别构建五份流，在拆分内部保持 Parquet 的物理文档顺序。三个训练子集有嵌套，不能将其样本数相加作为独立训练量。

## 构建与复核

在项目根目录运行以下命令。第一条单独运行构造数据测试。第二条在目标目录尚未建立时完成测试、编码、完整校验和基准，最后原子发布整个目录。已有产物可用第三条独立复核。第四条可在另一种机器负载下重新测量并打印结果。

~~~bash
.venv/bin/python -m unittest -v data.pipeline.tests.test_pipeline
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -um data.pipeline.encode
.venv/bin/python -m data.pipeline.verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m data.pipeline.benchmark
~~~

config.py 保存路径、格式和固定模型校验值。encode.py 以每批 128 篇读取 text，使用 tokenizer.config.load() 和 add_special_tokens=False 编码。逐篇检查正文 ID 在 1 到 8191 之间，末尾写入一个值为 0 的 EOS。空文档写一个 EOS。字面字符串 <|endoftext|> 按正文编码。文件为无头部的小端 uint16 连续数组。临时目录与最终目录位于同一卷，五个文件都通过校验后再发布。

verify.py 分块扫描完整文件，核对长度、EOS、值域和 SHA-256，并与上一阶段评估的正文 Token 总数比对。以 EOS 位置独立重建文档边界，以种子 42 选 64 个文档行号并补充首尾行，回到对应 Parquet 行组，用单文档编码逐项核对至 EOS。tests/test_pipeline.py 使用构造数据检查字节读回、空文档、跨 EOS、尾部、索引、多进程和重放顺序。

最终目录 data/pretraining/fineweb/tokenized/bpe_8192/ 包含 train/{pilot,small,base}.bin、validation.bin、test.bin、manifest.json、report.json。清单记录文件散列与运行环境，报告保存每个拆分的文档数、Token 数、样本数、舍弃预测目标、抽查行号、耗时及基准。encode_seconds 仅计批量编码调用，write_seconds 包括二进制写入和最终 fsync。每份 wall_seconds 还包含读取、检查、类型转换、散列及抽样验证。

## Dataset 与 DataLoader

~~~python
from data.pipeline.config import OUTPUT
from data.pipeline.dataset import GPTDataset
from data.pipeline.dataloader import make_loader

ds = GPTDataset(OUTPUT / "train/base.bin", context_length=512)
x, y = ds[0]
loader = make_loader("Base", context_length=512, batch_size=16,
                     num_workers=0, seed=42, drop_last=False)
for epoch in range(2):
    for x, y in loader:
        pass  # x、y 为 CPU 上的 torch.long 张量
~~~

长度为 D 的流和上下文 L 产生 max(0,D-1)//L 个样本。样本 i 从 i*L 读取 L+1 个连续 Token，将前 L 和后 L 项分别作为 X、Y。同一样本的 X/Y 是一个窗口的偏移视图，应避免原地修改。相邻样本共用一个边缘 Token，每个已用预测目标仅占一个位置，EOS 和跨文档预测保留。末尾剩余预测目标数为 max(0,D-1)%L。最后不足 batch_size 的完整样本组成短 Batch，drop_last 可调整这一行为。

dataset.py 在每个进程首次读取时建立只读 memmap，复制单个窗口并转为 int64。dataloader.py 支持 Pilot、Small、Base、Validation、Test，默认只打乱训练拆分。可设置 shuffle、seed、num_workers、persistent_workers、pin_memory、batch_size、context_length 和 drop_last。跨 epoch 复用同一个 loader 可得到新的训练顺序，按同样配置和种子重建 loader 可重放顺序。num_workers=0 时自动关闭 persistent_workers。

## 性能测量

benchmark.py 在 Base 上测试 0、2、4、8 个 Worker，固定 L=512、batch_size=16、seed=42、shuffle=True、drop_last=False、pin_memory=False。有 Worker 时允许持久化。每个配置运行三轮并改变配置间次序，每轮预热 32 个 Batch，随后计时 256 个 Batch。每个 Batch 包含 8,192 个预测位置。报告各指标三轮中位数，P95 先对轮内每个 next() 调用计时。PSS 是计时结束、Worker 仍存活时父进程及后代的比例集大小快照，含运行时、映射页和共享页分摊，不代表峰值或流的总大小。

构建与复核会预热操作系统文件页缓存。首 Batch 延迟另记，包含创建迭代器、首次取样和进程启动等开销。CPU 加载基准未包含设备复制和模型计算。CUDA 可用时，另对一批验证数据执行传输、同步和读回比对。
