"""Encode frozen datasets once each; persist only aggregate measurements."""
from collections import Counter
import json
import math
import statistics
import time
import unittest
import sys
import pyarrow.parquet as pq
from .config import CORPUS, EOT, FILES, OUT, load, sha, write_json
from .inspect import inspect
from .tests.test_tokenizer import BaselineTests


def correctness():
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(BaselineTests)
    names = [test.id() for test in suite]
    result = unittest.TextTestRunner(stream=sys.stdout,verbosity=2).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Tokenizer tests failed")
    return {k:"passed" for k in names}


def measure(tok, name):
    filename, expected_docs, expected_tokens = FILES[name]
    pf = pq.ParquetFile(CORPUS/filename)
    if pf.metadata.num_rows != expected_docs:
        raise ValueError(f"Invalid {name} metadata")
    wall = time.perf_counter()
    chars = nbytes = fineweb = matches = literal_docs = 0
    enc_seconds = 0.
    lengths, used = [], set()
    for batch in pf.iter_batches(batch_size=128,columns=["text","token_count"]):
        texts = batch.column(0).to_pylist()
        t = time.perf_counter()
        enc = tok.encode_batch_fast(texts,add_special_tokens=False)
        enc_seconds += time.perf_counter()-t
        ids = [x.ids for x in enc]
        del enc
        decoded = tok.decode_batch(ids,skip_special_tokens=False)
        matches += sum(a==b for a,b in zip(texts,decoded,strict=True))
        for seq in ids:
            used.update(seq)
            lengths.append(len(seq))
        chars += sum(map(len,texts))
        nbytes += sum(len(s.encode("utf-8")) for s in texts)
        fineweb += sum(batch.column(1).to_pylist())
        literal_docs += sum(EOT in s for s in texts)
        if len(lengths)%65536==0:
            print(name,len(lengths),flush=True)
    docs, total = len(lengths),sum(lengths)
    if (docs,fineweb,matches)!=(expected_docs,expected_tokens,expected_docs):
        raise ValueError(f"Incomplete or lossy {name}: {docs}, {fineweb}, {matches}")
    if tok.token_to_id(EOT) in used or not used.issubset(range(tok.get_vocab_size())):
        raise ValueError("Unexpected ordinary-text token ID")
    lengths.sort()
    return dict(documents=docs,characters=chars,utf8_bytes=nbytes,fineweb_tokens=fineweb,
                actual_tokens=total,expansion=total/fineweb,characters_per_token=chars/total,
                bytes_per_token=nbytes/total, document_tokens=dict(min=lengths[0],max=lengths[-1],
                mean=total/docs,median=statistics.median(lengths),
                p95=lengths[math.ceil(.95*docs)-1],p99=lengths[math.ceil(.99*docs)-1]),
                vocabulary_ids_used=len(used),vocabulary_utilization=len(used)/tok.get_vocab_size(),
                roundtrip_matches=matches,roundtrip_accuracy=matches/docs,unknown_token_rate=0,
                literal_boundary_documents=literal_docs,encoding_seconds=enc_seconds,
                tokens_per_second=total/enc_seconds,utf8_bytes_per_second=nbytes/enc_seconds,
                evaluation_seconds=time.perf_counter()-wall)


def main():
    dest = OUT/"evaluation_report.json"
    if dest.exists():
        raise FileExistsError("Completed evaluation exists")
    start = time.perf_counter()
    manifest = json.loads((OUT/"manifest.json").read_text())
    for name,digest in manifest["sha256"].items():
        if sha(OUT/name)!=digest:
            raise ValueError("Artifact hash mismatch: "+name)
    tests = correctness()
    tok = load()
    report = dict(tokenizer_sha256=sha(OUT/"tokenizer.json"),tests=tests,inspection=inspect(),
                  metrics=dict(characters="Unicode code points", ratios="corpus totals, unweighted by dataset",
                  tokens="ordinary text, no boundary appended", percentiles="nearest rank P95/P99; standard median",
                  utilization="distinct emitted IDs / entire vocabulary including reserved ID",
                  unknown="no UNK configured; emitted IDs range-checked and every document round-tripped",
                  throughput="tokens and UTF-8 bytes / encode_batch_fast wall time, excluding I/O, ID extraction and decoding",
                  roundtrip="exact Unicode string matches / documents"),
                  datasets={})
    for name in FILES:
        report["datasets"][name] = measure(tok,name)
        print(name,report["datasets"][name],flush=True)
    report["evaluation_seconds"] = time.perf_counter()-start
    write_json(dest,report)


if __name__ == "__main__":
    main()
