# Mini-GPT Byte-level BPE

本次模型从 FineWeb Pilot 的 14,670 篇文档独立学习。项目根目录为 实验服务器 上的 `mini-gpt/`。环境为 Python 3.11.9、PyArrow 25.0.1、Tokenizers 0.21.4，使用 CPU 和 12 个 Rayon 线程。

## 训练原理与输入

train.py 核对 corpus/manifest.json 中 Pilot 的 SHA-256，通过 PyArrow 每批读取 128 篇，仅把 train/pilot.parquet 的 text 列交给训练迭代器。ByteLevel 使用标准正则预切分，将每个片段的 UTF-8 字节映射成 256 个可逆符号，保留大小写和空白。BPE 在片段内统计相邻符号对并按频率迭代合并，最低频率为 2。基础字节和保留符号计入目标词表。编码复用训练出的规则顺序，解码将符号还原为字节再解为文本。Normalizer 为空，add_prefix_space 为 false。

实际词表含 256 个基础字节、7,935 个合并所得 Token 和一个文档边界 Token，合计 8,192。边界 <|endoftext|> 的 ID 为 0。普通网页文本支持完整 UTF-8 字符覆盖。本模型在英文 Pilot 上学习，多字节字符有时需要多个 Token。

## 项目文件与命令

tokenizer/config.py 定义路径、参数和普通文本加载函数。train.py 训练并发布模型；inspect.py 打印字节映射、前 30 条规则和代表性文本的逐步编码；tests/test_tokenizer.py 验证边界、往返、词表和序列化；evaluate.py 在冻结模型上评估。

在项目根目录运行模块，以免 inspect.py 与标准库 inspect 同名。训练命令供在空产物目录下复现使用。已存在的产物受到保护。读取既有报告即可查看本次 Test 评估。

~~~bash
.venv/bin/python -m tokenizer.train
.venv/bin/python -m unittest -v tokenizer.tests.test_tokenizer
.venv/bin/python -m tokenizer.inspect
.venv/bin/python -m tokenizer.evaluate
~~~

输入位于 data/pretraining/fineweb/corpus/。训练只读 train/pilot.parquet。固定模型后分别评估 train/{pilot,small,base}.parquet、validation.parquet 和 test.parquet。Test 在最后独立处理一次。三个训练子集有嵌套，跨子集相加会重复计数。

产物目录为 data/tokenizer/bpe_8192/。tokenizer.json 是完整模型，vocab.json 和 merges.txt 单独保存词表和有序规则。config.json 记录配置，manifest.json 记录版本、文档数、输入和模型 SHA-256 及训练耗时。evaluation_report.json 记录测试、实际编码示例、字节映射和全部统计。

## 加载与文档边界

~~~python
from tokenizer.config import load, EOT

tok = load()
text = "literal <|endoftext|> here"
ids = tok.encode(text, add_special_tokens=False).ids
assert tok.decode(ids) == text
boundary_id = tok.token_to_id(EOT)
assert boundary_id not in ids
~~~

独立加载时使用 Tokenizer.from_file("data/tokenizer/bpe_8192/tokenizer.json") 并设置 tok.encode_special_tokens = True。Tokenizers 0.21.4 的该选项是运行时状态，JSON 默认重新加载后的值为 False，会把正文中的保留拼写直接编码为 ID 0。add_special_tokens=False 单独使用不足以区分这种情况。load() 已设置普通文本模式。真正的文档边界通过 token_to_id 查询并显式添加。模型没有自动附加边界的后处理器。

## 评估口径

统计覆盖每篇完整文本。字符数按 Unicode 码点，字节数按 UTF-8，字符/Token 和字节/Token 用全语料总数相除。Expansion 为实际 Token 总数除以同一份语料的 FineWeb token_count 总和。文长均值按文档计算，中位数采用标准样本中位数，P95/P99 采用最近秩。利用率分母为含保留标记的全部 8,192 个 ID。往返按原字符串逐篇比对；模型没有 UNK，另检查输出 ID 合法、无边界混入及解码无损。

吞吐量计时覆盖 encode_batch_fast 调用，使用每批 128 篇的输入，包括预切分和 BPE 编码。读盘、复制 ID 到 Python、解码和汇总另计入端到端评估时间。仅保存聚合结果和少量指定示例。
