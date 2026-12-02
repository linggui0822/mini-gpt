import hashlib
import json
import random
import sys
import unittest
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from .config import CONTEXT, CORPUS, DTYPE, FILES, MODEL, OUTPUT, VOCAB, checked_tokenizer, sha
from .dataset import GPTDataset


def run_tests():
    suite = unittest.defaultTestLoader.loadTestsFromName("data.pipeline.tests.test_pipeline")
    def cases(items):
        for item in items:
            if isinstance(item,unittest.TestSuite):
                yield from cases(item)
            else:
                yield item.id()
    names = list(cases(suite))
    result = unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    if not result.wasSuccessful() or not result.testsRun:
        raise RuntimeError("Pipeline tests failed")
    return dict(passed=names,count=result.testsRun)


def verify_stream(source, path, tok, expected):
    pf = pq.ParquetFile(source)
    count = pf.metadata.num_rows
    if count != expected["documents"]:
        raise ValueError("Input row count mismatch")
    ds = GPTDataset(path)
    ends = []
    digest = hashlib.sha256()
    low, high, pos = VOCAB, -1, 0
    with path.open("rb") as f:
        while block := f.read(4*1024*1024):
            digest.update(block)
            values = np.frombuffer(block,dtype=DTYPE)
            ends.append(np.flatnonzero(values==0)+pos)
            low,high = min(low,int(values.min())),max(high,int(values.max()))
            pos += len(values)
    ends = np.concatenate(ends)
    if (len(ends)!=count or pos-count!=expected["actual_tokens"] or ends[-1]!=pos-1 or
            low!=0 or high>=VOCAB or path.stat().st_size!=pos*2):
        raise ValueError(f"Invalid stream {path}")
    # Delimiters are located by scanning the published byte layout, independently of the writer.
    rows = sorted({0,count-1,*random.Random(42).sample(range(count),min(64,count))})
    stream = np.memmap(path,dtype=DTYPE,mode="r")
    offset = cursor = 0
    for group in range(pf.num_row_groups):
        stop = offset+pf.metadata.row_group(group).num_rows
        if cursor<len(rows) and rows[cursor]<stop:
            col = pf.read_row_group(group,columns=["text"]).column(0)
            while cursor<len(rows) and rows[cursor]<stop:
                row = rows[cursor]
                ids = tok.encode(col[row-offset].as_py(),add_special_tokens=False).ids+[0]
                first = 0 if row==0 else ends[row-1]+1
                if not np.array_equal(stream[first:ends[row]+1],ids):
                    raise ValueError(f"Re-encoding mismatch at {source}:{row}")
                cursor += 1
        offset = stop
    if cursor!=len(rows):
        raise ValueError("Incomplete sample verification")
    return dict(documents=count,body_tokens=pos-count,eos=count,total_tokens=pos,bytes=path.stat().st_size,
                min_id=low,max_id=high,sha256=digest.hexdigest(),context_length=CONTEXT,
                samples=len(ds),unused_targets=ds.unused_targets,verified_rows=rows,sample_seed=42)


def main():
    tok = checked_tokenizer()
    manifest = json.loads((OUTPUT/"manifest.json").read_text())
    refs = json.loads((MODEL.parent/"evaluation_report.json").read_text())["datasets"]
    for split, stem in FILES.items():
        source = CORPUS/(stem+".parquet")
        info = manifest["files"][split]
        if sha(source)!=info["source_sha256"]:
            raise ValueError("Input hash mismatch")
        stats = verify_stream(source,OUTPUT/(stem+".bin"),tok,refs[split])
        if stats["sha256"]!=info["output_sha256"]:
            raise ValueError("Output hash mismatch")
        print(split,stats["samples"],"OK")


if __name__ == "__main__":
    main()
