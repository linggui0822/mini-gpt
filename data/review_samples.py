
import json
import random
from pathlib import Path

# 1. 文件路径
BASE = Path(__file__).resolve().parent / "pretraining" / "fineweb"
SOURCE = BASE / "audit" / "samples" / "sample_1000.jsonl"
OUTPUT = BASE / "audit" / "samples" / "manual_review.md"

# 2. 读取抽样数据
with SOURCE.open("r", encoding="utf-8") as f:
    rows = [json.loads(line) for line in f]

rng = random.Random(42)

# 3. 构建不同类型的审查样本
groups = {
    "随机样本": rng.sample(rows, 30),

    "低语言分数样本": sorted(
        rows,
        key=lambda x: x["language_score"]
    )[:5],

    "最短文本样本": sorted(
        rows,
        key=lambda x: len(x["text"])
    )[:5],

    "最长文本样本": sorted(
        rows,
        key=lambda x: len(x["text"]),
        reverse=True
    )[:5]
}

# 4. 生成可阅读的 Markdown 文件
with OUTPUT.open("w", encoding="utf-8") as f:

    f.write("# FineWeb 数据质量人工审查\n\n")

    for category, documents in groups.items():

        f.write(f"\n## {category}\n\n")

        for i, row in enumerate(documents, 1):

            text = row["text"]

            f.write(f"### Document {i}\n\n")
            f.write(f"- ID: {row.get('id')}\n")
            f.write(f"- URL: {row.get('url')}\n")
            f.write(f"- 字符数: {len(text)}\n")
            f.write(f"- Token数: {row.get('token_count')}\n")
            f.write(f"- 语言分数: {row.get('language_score')}\n\n")

            # 长文档仅展示开头和结尾
            if len(text) > 2000:
                preview = (
                    text[:1500]
                    + "\n\n[中间内容省略]\n\n"
                    + text[-500:]
                )
            else:
                preview = text

            f.write(preview)
            f.write("\n\n")

            f.write("**人工判断：保留 / 清洗 / 删除 / 待检查**\n\n")
            f.write("**存在的问题：** \n\n")
            f.write("---\n\n")

print("人工审查文件已生成：")
print(OUTPUT)
