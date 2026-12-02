"""Independently replay seed-42 selection and compare every output value."""
from bisect import bisect_left
import json
import hashlib
import pyarrow as pa
import pyarrow.parquet as pq
from .config import *


class Reader:
    def __init__(self, file):
        self.stream = iter(file.iter_batches(batch_size=BATCH))
        self.rest = None

    def compare(self, expected):
        offset = 0
        while offset < len(expected):
            if self.rest is None:
                self.rest = next(self.stream)
            n = min(len(expected)-offset, len(self.rest))
            if not self.rest.slice(0,n).equals(expected.slice(offset,n)):
                raise ValueError("Output differs from ranked source rows")
            offset += n
            self.rest = self.rest.slice(n) if n < len(self.rest) else None

    def finish(self):
        if self.rest is not None or next(self.stream, None) is not None:
            raise ValueError("Unexpected extra output rows")


def verify(stage, manifest, check_hash=True):
    if check_hash and checksum(SOURCE) != manifest["source_sha256"]:
        raise ValueError("Source checksum mismatch")
    source = pq.ParquetFile(SOURCE)
    keys = [manifest["inclusive_upper_keys"][k] for k in TARGETS]
    if keys != sorted(set(keys)) or source.metadata.num_rows != ROWS:
        raise ValueError("Invalid manifest boundaries or input size")
    readers = {}
    counts, totals, last = [0]*5, [0]*5, [None]*5
    for name,p in PATHS.items():
        f = pq.ParquetFile(stage/p)
        if not f.schema_arrow.equals(source.schema_arrow, check_metadata=True):
            raise ValueError(f"Schema mismatch: {name}")
        if check_hash and checksum(stage/p) != manifest["files"][name]["sha256"]:
            raise ValueError(f"Checksum mismatch: {name}")
        readers[name] = Reader(f)
    seen_ids, seen_text = set(), set()
    scanned = 0
    for batch in source.iter_batches(batch_size=BATCH):
        indices = [[] for _ in TARGETS]
        for row,doc in enumerate(batch.column("id").to_pylist()):
            h = hashlib.sha256(str(SEED).encode("ascii")+bytes([0])+doc.encode()).hexdigest()
            code = bisect_left(keys, h)
            if code == len(keys):
                continue
            text = batch.column("text")[row].as_py()
            digest = hashlib.sha256(text.encode()).digest()
            if doc in seen_ids or digest in seen_text:
                raise ValueError("Repeated ID or identical text in disjoint validation/test/base union")
            seen_ids.add(doc)
            seen_text.add(digest)
            tokens = batch.column("token_count")[row].as_py()
            for i in ([code] if code < 2 else range(code,5)):
                indices[i].append(row)
                totals[i] += tokens
                if h == keys[i]:
                    last[i] = tokens
        for i,name in enumerate(TARGETS):
            if indices[i]:
                readers[name].compare(batch.take(pa.array(indices[i])))
                counts[i] += len(indices[i])
        scanned += len(batch)
        if scanned % 1048576 == 0:
            progress("independent replay", scanned)
    for i,(name,target) in enumerate(TARGETS.items()):
        readers[name].finish()
        if last[i] is None or not totals[i]-last[i] < target <= totals[i]:
            raise ValueError(f"Invalid whole-document boundary: {name}")
    if not counts[2] < counts[3] < counts[4]:
        raise ValueError("Training subsets must be strictly nested")
    return dict(source_rows_replayed=scanned, all_columns_match=True, schemas_match=True,
                seed_replay_matches=True, strict_train_prefixes=True,
                unexpected_id_intersections=0, unexpected_raw_text_intersections=0,
                distinct_union_documents=len(seen_ids), output_rows=dict(zip(TARGETS,counts)),
                estimated_tokens=dict(zip(TARGETS,totals)), boundary_doc_tokens=dict(zip(TARGETS,last)))


if __name__ == "__main__":
    print(json.dumps(verify(OUT,json.loads((OUT/"manifest.json").read_text())), indent=2))
