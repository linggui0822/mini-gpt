
from pathlib import Path
import pyarrow.parquet as pq

# 1. 确定数据集路径
root = Path("data/pretraining/fineweb/raw/sample-10BT/partial")

# 2. 获取所有 Parquet 文件
files = sorted(root.glob("*.parquet"))
assert files, "没有找到 Parquet 文件"

print("文件数量:", len(files))

# 3. 检查数据集结构
total_rows = 0

for file in files:
    pf = pq.ParquetFile(file)
    rows = pf.metadata.num_rows
    total_rows += rows

    print("\n文件:", file.name)
    print("文档数量:", rows)
    print("Row Groups:", pf.metadata.num_row_groups)

print("\n总文档数量:", total_rows)

# 4. 查看 Schema
pf = pq.ParquetFile(files[0])

print("\n========== Schema ==========")
print(pf.schema_arrow)

# 5. 读取前三篇文档
for batch in pf.iter_batches(batch_size=3):
    for i, row in enumerate(batch.to_pylist(), 1):
        print(f"\n========== Document {i} ==========")

        for key, value in row.items():
            if key == "text" and isinstance(value, str):
                value = value[:500]

        print(f"{key}: {value}")

    break
