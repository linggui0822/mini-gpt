"""Build streams in a private directory, verify and benchmark, then publish."""
import json
import os
import platform
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pyarrow
import pyarrow.parquet as pq
import tokenizers
import torch
from .config import (CORPUS, DTYPE, EOS, FILES, MODEL, MODEL_SHA, OUTPUT, ROOT,
                     VOCAB, checked_tokenizer, save, sha)


def write_stream(source, target, tok, batch_size=128):
    docs = body = 0
    encode_sec = write_sec = 0.
    with target.open("xb") as output:
        for batch in pq.ParquetFile(source).iter_batches(batch_size=batch_size,columns=["text"]):
            texts = batch.column(0).to_pylist()
            start = time.perf_counter()
            encoded = tok.encode_batch_fast(texts,add_special_tokens=False)
            encode_sec += time.perf_counter()-start
            data = np.empty(sum(len(x) for x in encoded)+len(encoded),dtype=DTYPE)
            offset = 0
            for item in encoded:
                ids = item.ids
                if ids and (min(ids)<=EOS or max(ids)>=VOCAB):
                    raise ValueError(f"Invalid ordinary token at document {docs}")
                end = offset+len(ids)
                data[offset:end] = ids
                data[end] = EOS
                offset = end+1
                docs += 1
                body += len(ids)
            start = time.perf_counter()
            data.tofile(output)
            write_sec += time.perf_counter()-start
            if docs%65536==0:
                print(target.name,docs,flush=True)
        start = time.perf_counter()
        output.flush()
        os.fsync(output.fileno())
        write_sec += time.perf_counter()-start
    return dict(documents=docs,body_tokens=body,encode_seconds=encode_sec,write_seconds=write_sec)


def main():
    from .verify import verify_stream, run_tests
    from .benchmark import benchmark
    start = time.perf_counter()
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    tok = checked_tokenizer()
    tests = run_tests()
    refs = json.loads((MODEL.parent/"evaluation_report.json").read_text())
    if refs["tokenizer_sha256"] != MODEL_SHA:
        raise ValueError("Prior evaluation used a different model")
    inputs = json.loads((CORPUS/"manifest.json").read_text())["files"]
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT.parent) as tmp:
        stage = Path(tmp)/OUTPUT.name
        (stage/"train").mkdir(parents=True)
        manifest = dict(tokenizer=str(MODEL.relative_to(ROOT)),tokenizer_sha256=MODEL_SHA,
                        eos_id=EOS,vocab_size=VOCAB,dtype=DTYPE,endianness="little",
                        rule="Parquet physical order, ordinary text IDs then one EOS per document, no header",
                        versions=dict(python=platform.python_version(),numpy=np.__version__,pytorch=torch.__version__,
                                      pyarrow=pyarrow.__version__,tokenizers=tokenizers.__version__),files={})
        report = dict(tests=tests,datasets={})
        for split, stem in FILES.items():
            source, target = CORPUS/(stem+".parquet"),stage/(stem+".bin")
            t = time.perf_counter()
            digest = sha(source)
            if digest!=inputs[split.lower()]["sha256"]:
                raise ValueError(f"{split} input SHA mismatch")
            stats = write_stream(source,target,tok)
            verified = verify_stream(source,target,tok,refs["datasets"][split])
            if stats["documents"]!=verified["documents"] or stats["body_tokens"]!=verified["body_tokens"]:
                raise ValueError("Independent stream counts differ")
            manifest["files"][split] = dict(source=str(source.relative_to(ROOT)),source_sha256=digest,
                    output=str((OUTPUT/(stem+".bin")).relative_to(ROOT)),output_sha256=verified["sha256"])
            report["datasets"][split] = dict(**verified,encode_seconds=stats["encode_seconds"],
                        write_seconds=stats["write_seconds"],wall_seconds=time.perf_counter()-t)
            print(split,verified["total_tokens"],"verified",flush=True)
        report["benchmark"] = benchmark(stage)
        report["wall_seconds"] = time.perf_counter()-start
        save(stage/"manifest.json",manifest)
        save(stage/"report.json",report)
        stage.rename(OUTPUT)
    print("Published",OUTPUT,flush=True)


if __name__ == "__main__":
    main()
