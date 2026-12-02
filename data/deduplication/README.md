# FineWeb sample-10BT 去重

在 实验服务器 的项目根目录执行。使用已有的 Python 3.11 项目环境、PyArrow、NumPy，以及机器自带的支持 C++17 的 g++。Python 负责 Parquet 读写和阶段编排，C++ 加速 MinHash、LSH 候选枚举和精确 Jaccard。

原始目录为 `data/pretraining/fineweb/raw/sample-10BT/partial`，固定读取 `000_00000.parquet` 至 `014_00000.parquet`。启动时检查 15 个分片、14,868,862 行、各分片的 Schema 及相关文件属性。稳定文档顺序为文件名升序，再按文件内的物理行顺序。输出正文和原字段保留原值。

## 算法

1. 精确去重计算原始 UTF-8 文本和保守规范化文本的两个 SHA-256。规范化执行 NFC、将 CRLF 或 CR 转成 LF、去掉首尾空白。按规范化摘要的前 5 位划分磁盘索引，再在分区内按完整摘要分组。每个规范化等价类保留最早一行。一个原始摘要第二次及以后出现的删除行标为 `raw_exact`。其余删除行标为 `normalized_only`。代表始终是所在规范化等价类的首行。
2. 从精确去重保留文档生成 word 5-gram 集合。分词用 Unicode NFC 和 casefold，单词定义为连续 Unicode 字母和数字。少于 5 个单词的保留行不生成签名。排序和交集先比较 shingle 哈希，遇到相同哈希会比较完整的五词序列。
3. 用同一组固定种子 42 的 128 个 32 位仿射置换求最小值，随后生成 16 个带哈希，每带 8 个签名值。每次处理一篇完整签名，按分片存带哈希和精确 shingle。每个带独立排序和分桶。每对文档只会在首次相撞的带内输出，按较晚文档的行序号分区。桶大小统计用 [1,2)、[2,4)、[4,8) 等区间。
4. 对每个候选对计算真实 shingle 交集和并集，三个阈值 0.80、0.85、0.90 独立判断。按较晚文档顺序遍历，每行若和某个更早且仍保留的文档直接达到该阈值，映射到最早的这一类文档。用整数交叉乘比较阈值。

## 运行与验证

~~~bash
export OPENBLAS_NUM_THREADS=1
.venv/bin/python -m unittest discover -s data/deduplication/tests -v
.venv/bin/python -m data.deduplication.pipeline --inspect
root=data/pretraining/fineweb/dedup
.venv/bin/python -m data.deduplication.pipeline --sample 1000 --output "$root/intermediate/samples/n1000"
.venv/bin/python -m data.deduplication.pipeline --sample 25000 --output "$root/intermediate/samples/n25000"
.venv/bin/python -m data.deduplication.pipeline --sample 100000 --output "$root/intermediate/samples/n100000"
.venv/bin/python -m data.deduplication.pipeline --workers 6
.venv/bin/python -m data.deduplication.verify
.venv/bin/python -m data.deduplication.reporting
~~~

1000 行从 15 个原始分片分层抽样并保持原行序，以独立 Python word 5-gram 实现穷举精确去重后、具有有效 shingle 的所有文档对。Precision 和 Recall 衡量最终判为阳性的文档对。Candidate Reduction 为 1 减去候选对数除以全部可比较对数。空分母写入 JSON 的 null。较大样本从各分片抽取连续块，用于测试真实局部模板的开销。

进度写到标准输出，可在持续运行的远程终端查看。默认路径下的主体状态写入 `dedup/reports/status.json`。同一输入和输出路径重新执行时可复用已完成的分片、带、候选评分分区和导出检查点。建议在同一运行中保持代码和参数一致。输入清单变化时需要指定新的输出路径。预留 30 GiB 空间。此次全量运行的 intermediate/near 指向 实验服务器 的 NVMe 暂存目录，最终 Parquet 与报告写回项目的数据盘。该目录需要保留到运行和验证结束，以便续跑。大型桶不会被跳过，候选数量和 I/O 可能随桶大小超线性增长。

如需要在另一台 Linux 服务器上复现 SSD 暂存，先通过 df 确认目标卷有足够空间，再在运行前把 dedup/intermediate/near 链接到该卷上一个新建的空目录。原始输入和最终产物均由运行参数指定。主任务用 6 个 worker，另用 2 个低优先级进程为已写完的精确分片提前生成 shingle 检查点。CPU 统计覆盖主任务和直属子进程，独立预计算及 0.90 阈值的 SSD 预合并不计入该数值。逐分片导出结束后，0.90 单文件可提前在 SSD 上用同一个 PyArrow 合并函数生成，经行数校验后再原子发布到项目的数据盘。

### 含真阳性的补充验证

随机千篇和两个早期富集样本缺少达到阈值的真阳性。匹配前 64 字节规范化文本的真实文档池提供了独立挑战样本。先用真实 shingle 的 Jaccard 对抽取的候选进行分层，取不同区间和随机填充共 1,000 篇，再穷举这 1,000 篇内部的文档对作为真值。该选样过程独立于 MinHash 和 LSH，报告中的样本召回率对应这一挑战集。完整输出中的 Candidate Reduction 以全部可比较文档对为分母，Precision 和 Recall 来自穷举样本。

~~~bash
.venv/bin/python -m data.deduplication.positive_validation --independent \
  --output "$root/intermediate/samples/n1000-independent"
~~~

## 实验服务器 全量结果

本次任务已完成 15 个 FineWeb 分片的全量去重和产物校验。精确去重保留 14,817,470 篇。0.80、0.85、0.90 依次保留 14,797,808、14,800,603 和 14,803,924 篇。完整文档统计、验证、时间与资源记录见结果报告。

运行后可在 `data/pretraining/fineweb/dedup/reports/RESULTS.md` 查看全量结果报告。

## 数据文件

| 路径相对于 dedup/ | 内容 |
| --- | --- |
| exact/unique.parquet | SHA-256 去重后的正文与原始元数据 |
| exact/duplicates.parquet | 精确删除行、原文档与代表文档 ID、源分片和分类 |
| near/candidate_pairs.parquet | LSH 去重候选，两个列值都是零基原始全局行序号 |
| near/scored_pairs.parquet | 同一批候选的交集大小、并集大小和 Jaccard |
| near/t080/、near/t085/、near/t090/ | 各自的 unique.parquet、duplicates.parquet 和 report.json |
| exact/report.json、near/report.json | 阶段统计和资源数据 |
| reports/summary.json、reports/input.json | 汇总与输入清单 |
| reports/verification.json、reports/RESULTS.md | 全量产物校验和结果汇报 |
| reports/full.log、reports/resource-samples.tsv | 运行日志和采样资源记录 |
| intermediate/samples/n1000/reports/validation.json | 随机千篇的穷举对照指标 |
| intermediate/samples/n1000-independent/reports/validation.json | 从原文前缀独立选出的千篇挑战集指标 |
| reports/delivery.json | 汇总、验证、样本及分布统计的机器可读版本 |
| intermediate/ | 算法检查点、样本和编译产物 |

当 `reports/summary.json` 的 complete 为 true，所选阈值的 `near/t0XX/unique.parquet` 可由后续 Tokenizer 工作读取 `text` 列。三个阈值是独立实验结果。CPU 秒数可超过墙钟时间。报告的峰值 RSS 是单进程峰值，含映射文件的驻留页。
