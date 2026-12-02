#随机抽样，统计分析，质量审计

import json
import random
import hashlib
from pathlib import Path
from collections import Counter, defaultdict
from bisect import bisect_right
from statistics import mean, median
from urllib.parse import urlparse

import pyarrow as pa
import pyarrow.parquet as pq


# =========================
# 1. 实验配置
# =========================

SAMPLE_SIZE = 1000
SEED = 42

rng = random.Random(SEED)

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "pretraining" / "fineweb"

RAW_DIR = BASE / "raw" / "sample-10BT" / "partial"
SAMPLE_DIR = BASE / "audit" / "samples"
STATS_DIR = BASE / "audit" / "statistics"

SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
STATS_DIR.mkdir(parents=True, exist_ok=True)

files = sorted(RAW_DIR.glob("*.parquet"))
assert files, "未找到 Parquet 文件"


# =========================
# 2. 建立全局文档索引
# =========================

groups = []
group_ends = []
total_rows = 0

for file in files:
    pf = pq.ParquetFile(file)

    for group_id in range(pf.num_row_groups):
        rows = pf.metadata.row_group(group_id).num_rows

        groups.append((file, group_id, total_rows))

        total_rows += rows
        group_ends.append(total_rows)

print("Parquet 文件数:", len(files))
print("总文档数:", total_rows)
print("总 Row Group 数:", len(groups))


# =========================
# 3. 全局随机抽样
# =========================

sample_indices = rng.sample(
    range(total_rows),
    min(SAMPLE_SIZE, total_rows)
)

selected_groups = defaultdict(list)

for index in sample_indices:
    group_index = bisect_right(group_ends, index)

    _, _, start = groups[group_index]

    local_index = index - start

    selected_groups[group_index].append(local_index)

samples = []

for i, (group_index, offsets) in enumerate(
    selected_groups.items(), 1
):
    file, group_id, _ = groups[group_index]

    pf = pq.ParquetFile(file)
    table = pf.read_row_group(group_id)

    selected = table.take(
        pa.array(offsets, type=pa.int64())
    )

    for row in selected.to_pylist():
        row["_source_file"] = file.name
        samples.append(row)

    if i % 20 == 0 or i == len(selected_groups):
        print(
            f"读取进度: {i}/{len(selected_groups)}",
            flush=True
        )

print("实际抽样数量:", len(samples))

rng.shuffle(samples)


# =========================
# 4. 保存抽样数据
# =========================

sample_path = SAMPLE_DIR / "sample_1000.jsonl"

with sample_path.open("w", encoding="utf-8") as f:
    for row in samples:
        f.write(
            json.dumps(
                row,
                ensure_ascii=False,
                default=str
            ) + "\n"
        )


# =========================
# 5. 数据统计
# =========================

char_lengths = []
token_lengths = []
language_scores = []

domains = Counter()
languages = Counter()
dumps = Counter()
hashes = Counter()

empty_count = 0

for row in samples:
    text = row.get("text")

    if not isinstance(text, str) or not text.strip():
        empty_count += 1
        continue

    char_lengths.append(len(text))

    token_count = row.get("token_count")

    if isinstance(token_count, (int, float)):
        token_lengths.append(token_count)

    score = row.get("language_score")

    if isinstance(score, (int, float)):
        language_scores.append(score)

    url = row.get("url") or ""
    domains[urlparse(url).netloc] += 1

    languages[str(row.get("language"))] += 1
    dumps[str(row.get("dump"))] += 1

    digest = hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()

    hashes[digest] += 1


# =========================
# 6. 生成统计报告
# =========================

def describe(values):
    if not values:
        return {}

    values = sorted(values)

    return {
        "min": values[0],
        "max": values[-1],
        "mean": round(mean(values), 2),
        "median": median(values),
        "p95": values[int(0.95 * (len(values) - 1))]
    }


duplicate_count = sum(
    count - 1
    for count in hashes.values()
)

valid_count = len(samples) - empty_count

report = {
    "random_seed": SEED,
    "parquet_files": [file.name for file in files],
    "total_documents": total_rows,
    "sample_documents": len(samples),
    "empty_documents": empty_count,

    "character_statistics": describe(char_lengths),
    "token_statistics": describe(token_lengths),
    "language_score_statistics": describe(language_scores),

    "exact_duplicate_count": duplicate_count,

    "sample_duplicate_rate": (
        duplicate_count / valid_count
        if valid_count else None
    ),

    "top_20_domains": domains.most_common(20),
    "language_distribution": dict(languages),
    "crawl_distribution": dict(dumps)
}

report_path = STATS_DIR / "sample_report.json"

with report_path.open("w", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        ensure_ascii=False,
        indent=4
    )

print("\n========== 数据统计报告 ==========")

print(
    json.dumps(
        report,
        ensure_ascii=False,
        indent=4
    )
)

print("\n抽样文件:", sample_path)
print("统计报告:", report_path)
