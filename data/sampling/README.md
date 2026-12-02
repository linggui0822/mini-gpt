# FineWeb 训练语料抽样

在 实验服务器 的 `mini-gpt/` 中使用项目 .venv 和 PyArrow。输入为 data/pretraining/fineweb/dedup/near/t085/unique.parquet。运行命令如下。

~~~bash
.venv/bin/python -m data.sampling.split
.venv/bin/python -m data.sampling.verify
~~~

按 UTF-8 编码的文档 id 生成 SHA-256 排序键。哈希输入由 ASCII 字符 42、一个零字节和 id 字节组成。用 GNU sort 以 C locale 在磁盘排序，发现重复键时中止。按升序先为 Validation 和 Test 各取满 200 万估计 token，再从剩余文档取前缀构成 Pilot、Small 和 Base，目标各为 1000 万、1 亿和 6 亿。每份取到首次达到或超过目标的完整文档。落盘按源文件物理行序以便流式导出和复核。

当前 Token 数来自 FineWeb 原始 token_count，后续需要使用我们自己的 Tokenizer 重新计算。保留所有列及正文。每次只读取一批文档，内存中保存源行的单字节分组标签。全量域名分布定期汇总到临时 SQLite，域名按主机名统计，含子域；字符长度按 Unicode 码点计算。report.json 包含全量与五份子集的相同统计口径及直方图区间。manifest.json 保存输入及输出文件 SHA-256、抽样边界和参数。

独立验证重新扫描全部源文档，重算种子排序键，并核实每个边界是首次达到目标的位置。逐批对照五份输出全部字段、行序和 Schema，并检查 Validation、Test 和 Base 并集中的文档 ID 和原文摘要唯一。严格前缀与行数共同证明训练子集严格嵌套。单独运行 verify 还会重算文件校验和。

输出在 data/pretraining/fineweb/corpus/，包含 train/{pilot,small,base}.parquet、validation.parquet、test.parquet、manifest.json 和 report.json。构建先写同卷临时目录 .corpus-sampling-42，经验证后统一发布。已存在的目标或工作目录会阻止新构建。
