"""Disk-backed global ordering. Abort on duplicate IDs or digest collisions."""
import os
import subprocess
import numpy as np
import pyarrow.parquet as pq
from .config import *


def select():
    source = pq.ParquetFile(SOURCE)
    if source.metadata.num_rows != ROWS:
        raise ValueError("Unexpected source row count")
    raw, ordered = WORK / "keys", WORK / "ordered"
    n = 0
    with raw.open("w", buffering=1048576) as out:
        for batch in source.iter_batches(batch_size=8192, columns=["id", "token_count"]):
            for doc, tokens in zip(*[col.to_pylist() for col in batch.columns]):
                if tokens is None or tokens < 0:
                    raise ValueError(f"Invalid token_count at row {n}")
                out.write(f"{rank(doc)} {n} {tokens}\n")
                n += 1
            if n % 1048576 == 0:
                progress("index", n)
    subprocess.run(["sort", "-S", "384M", "--parallel=2", "-T", str(WORK),
                    "-o", str(ordered), str(raw)], env={**os.environ, "LC_ALL":"C"}, check=True)
    labels = np.zeros(ROWS, dtype=np.uint8)
    totals = dict.fromkeys(TARGETS, 0)
    boundaries = {}
    previous = None
    with ordered.open() as stream:
        for line in stream:
            key, row, tokens = line.split()
            if key == previous:
                raise ValueError("Repeated document ID or SHA-256 collision")
            previous = key
            if len(boundaries) == 5:
                continue
            row, tokens = int(row), int(tokens)
            for code, name in enumerate(TARGETS, 1):
                if name in boundaries:
                    continue
                labels[row] = code
                active = [name] if code < 3 else list(TARGETS)[code-1:]
                for part in active:
                    totals[part] += tokens
                    if totals[part] >= TARGETS[part]:
                        boundaries[part] = key
                break
    if boundaries.keys() != TARGETS.keys():
        raise ValueError("Insufficient input tokens")
    return labels, boundaries
