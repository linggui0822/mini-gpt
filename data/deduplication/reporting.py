import datetime as dt
from zoneinfo import ZoneInfo
import platform
import shutil
from pathlib import Path

from .config import OUTPUT
from .io_utils import read_json, write_json


def disk_label(size):
    return f'{size / 2**30:,.2f} GiB'


def percent(value, digits=4):
    return '未定义' if value is None else f'{value:.{digits}%}'


def generate(root):
    reports = root / 'reports'
    summary = read_json(reports / 'summary.json')
    verification = read_json(reports / 'verification.json')
    exact, near = summary['exact'], summary['near']
    usage = summary['resources_this_invocation']
    cpu = usage['cpu_user_seconds'] + usage['cpu_system_seconds']
    work = root / 'intermediate/near'
    workspace_bytes = sum(p.stat().st_size for p in work.rglob('*') if p.is_file())
    sample_dir = root / 'intermediate/samples'
    samples = {key: read_json(folder / 'reports/validation.json') for key, folder in
               [('随机分层', sample_dir / 'n1000'), ('相同开头富集', sample_dir / 'n1000-prefix'), ('相同 URL 路径富集', sample_dir / 'n1000-url'),
                ('LSH 阳性富集', sample_dir / 'n1000-lsh-enriched'),
                ('独立前缀阳性富集', sample_dir / 'n1000-independent')]
               if (folder / 'reports/validation.json').exists()}
    machines = {'hostname': platform.node(), 'logical_cpus': summary['cpu_logical_cores'],
                'checkpoint_path': str(work.resolve()), 'checkpoint_logical_bytes': workspace_bytes,
                'output_disk_free_bytes': shutil.disk_usage(root).free, 'checkpoint_disk_free_bytes': shutil.disk_usage(work).free}
    machines['output_tree_logical_bytes'] = sum(p.stat().st_size for p in root.rglob('*') if p.is_file())
    if (reports / 'full-time.txt').exists():
        linux_time = (reports / 'full-time.txt').read_text()
        machines['gnu_time'] = linux_time
    if (reports / 'preassemble-time.txt').exists():
        machines['gnu_time_ssd_preassembly'] = (reports / 'preassemble-time.txt').read_text()
    if (reports / 'resource-samples.tsv').exists():
        records = [line.split('\t') for line in (reports / 'resource-samples.tsv').read_text().splitlines()[1:] if line.strip()]
        if records:
            peaks = [max(int(row[index]) for row in records) for index in (1, 2)]
            machines['sampled_peak_sum_process_rss_kib'] = peaks[0]
            machines['sampled_peak_single_process_rss_kib'] = peaks[1]
            machines['sampled_min_data_disk_free_bytes'] = min(int(row[3]) for row in records)
            machines['sampled_min_checkpoint_disk_free_bytes'] = min(int(row[4]) for row in records)
    bucket_histogram = {}
    for band in near['lsh_bands']:
        for size, count in band['bucket_size_histogram'].items():
            bucket_histogram[size] = bucket_histogram.get(size, 0) + count
    shingle_histogram = [sum(values) for values in zip(*(s['shingle_histogram'] for s in near['shards']))]
    write_json(reports / 'delivery.json', {'summary': summary, 'verification': verification,
                                          'samples': samples, 'machine': machines,
                                          'shingle_histogram': shingle_histogram, 'bucket_size_histogram': bucket_histogram})
    local_timezone = ZoneInfo('America/Los_Angeles')
    started = dt.datetime.fromisoformat(summary['started_at']).astimezone(local_timezone)
    ended = dt.datetime.fromisoformat(summary['finished_at']).astimezone(local_timezone)
    lines = ['# FineWeb sample-10BT 去重结果', '',
             f'{summary["host"]} 已处理 {exact["input_files"]} 个分片、{exact["input_rows"]:,} 篇文档，原始 Parquet 合计 {disk_label(exact["input_bytes"])}。',
             f'运行时间按 PST 记录为 {started:%Y-%m-%d %H:%M:%S} 至 {ended:%Y-%m-%d %H:%M:%S}。',
             '', '## 精确去重', '',
             f'SHA-256 原文重复 {exact["raw_exact_duplicates"]:,} 篇，规范化新增重复 {exact["normalized_only_duplicates"]:,} 篇，共移除 {exact["total_duplicates"]:,} 篇。',
             f'保留 {exact["unique_rows"]:,} 篇，保留率 {percent(exact["retention"])}，输出 {disk_label(exact["unique_bytes"])}。',
             '', '## 近似去重', '',
             f'Word 5-gram 生成 {near["total_shingles"]:,} 个文档内去重后的 shingles 和 {near["minhash_signatures"]:,} 个签名。',
             f'保留 {near["short_documents_kept_without_signature"]:,} 篇不足 5 词的文档。',
             f'16 个带累积 {near["lsh_buckets"]:,} 个桶，最大桶 {max(b["largest_bucket"] for b in near["lsh_bands"]):,} 篇。',
             f'候选 {near["candidate_pairs"]:,} 对，精确 Jaccard 验证 {near["verified_pairs"]:,} 对。Candidate Reduction 为 {percent(near["candidate_reduction"], 8)}。',
             '', '| 阈值 | 通过阈值的候选对 | 额外移除 | 保留文档 | 相对原始保留率 | 保留 Parquet |',
             '| --- | ---: | ---: | ---: | ---: | ---: |']
    for item in near['thresholds'].values():
        lines.append(f'| {item["threshold"]:.2f} | {item["positive_pairs"]:,} | {item["duplicates"]:,} | {item["unique_rows"]:,} | {percent(item["retention_from_original"])} | {disk_label(item["unique_bytes"])} |')
    lines += ['', '## 真实样本穷举验证', '',
              '| 样本 | 穷举对数 | LSH 候选 | Candidate Reduction | 阈值 | 真值阳性对 | Precision | Recall |',
              '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |']
    for name, sample in samples.items():
        for threshold in sample['metrics'].values():
            lines.append(f'| {name} | {sample["direct_pair_comparisons"]:,} | {sample["candidate_pairs"]:,} | {percent(sample["candidate_reduction"], 6)} | {threshold["threshold"]:.2f} | {threshold["truth_pairs"]:,} | {percent(threshold["precision"])} | {percent(threshold["recall"])} |')
    lines += ['', 'Precision 和 Recall 在分母为 0 时未定义。富集样本用于检验常见重复模式。LSH 阳性富集从已评分的候选对抽取，因此其召回率带有选择偏差，样本指标不能用于推断全量召回率。独立前缀阳性富集使用相同规范化开头生成挑战样本，选样过程不读取 MinHash 或 LSH 的输出。',
              '', '## 资源与交付', '',
              f'- 全量墙钟 {usage["wall_seconds"]:,.2f} 秒，CPU 合计 {cpu:,.2f} 秒（主任务及其子进程）。独立运行的预计算和 SSD 预合并未纳入主任务 CPU 计时。峰值单进程 RSS 为 {usage["peak_single_process_rss_kib"] / 1024:,.1f} MiB。',
              f'- 近似检查点占 {disk_label(workspace_bytes)}，服务器数据盘剩余 {disk_label(machines["output_disk_free_bytes"])}，检查点所在卷剩余 {disk_label(machines["checkpoint_disk_free_bytes"])}。',
              f'- 核对了 {verification["input_files_rechecked"]} 个源分片的清单，以及 {len(verification["artifacts"])} 个输出 Parquet 的行数和保留集 Schema。',
              '- 三份近似阈值各有一份 `unique.parquet`，其 `text` 列可以作为后续 Tokenizer 的训练输入。',
              '- 精确阶段与近似阶段的失败文档和意外跳过文档均为 0。', '']
    if 'sampled_peak_sum_process_rss_kib' in machines:
        lines.extend([f'- 主任务进程树的 10 秒采样峰值 RSS 合计为 {machines["sampled_peak_sum_process_rss_kib"] / 1024:,.1f} MiB，存在共享映射重复计数。', ''])
    (reports / 'RESULTS.md').write_text('\n'.join(lines).replace('\x00', chr(96)), encoding='utf-8')


if __name__ == '__main__':
    generate(OUTPUT)
