import json
import statistics
import time
from pathlib import Path
import numpy as np
import torch
from .config import OUTPUT
from .dataloader import make_loader


def tree_pss():
    """Linux proportional set size (KiB), parent and live descendants."""
    import os
    pending, seen, total = [os.getpid()],set(),0
    while pending:
        pid = pending.pop()
        if pid in seen:
            continue
        seen.add(pid)
        proc = Path("/proc")/str(pid)
        for task in (proc/"task").iterdir():
            try:
                pending.extend(map(int,(task/"children").read_text().split()))
            except FileNotFoundError:
                pass
        for line in (proc/"smaps_rollup").read_text().splitlines():
            if line.startswith("Pss:"):
                total += int(line.split()[1])
                break
    return total


def one(root,workers):
    loader = make_loader("Base",root=root,num_workers=workers,persistent_workers=workers>0)
    begin = time.perf_counter()
    it = iter(loader)
    x,y = next(it)
    startup = time.perf_counter()-begin
    for _ in range(31):
        next(it)
    latencies = []
    for _ in range(256):
        t = time.perf_counter()
        x,y = next(it)
        latencies.append(time.perf_counter()-t)
    elapsed = sum(latencies)
    if x.shape != (16,512) or x.dtype!=torch.long or not torch.equal(x[:,1:],y[:,:-1]):
        raise ValueError("Invalid benchmark batch")
    return dict(workers=workers,batches_per_second=256/elapsed,tokens_per_second=256*16*512/elapsed,
                mean_ms=1000*elapsed/256,p95_ms=float(np.percentile(latencies,95))*1000,
                first_batch_ms=startup*1000,post_measurement_pss_mib=tree_pss()/1024)


def benchmark(root):
    start = time.perf_counter()
    results = []
    for order in [(0,2,4,8),(8,4,2,0),(2,0,8,4)]:
        for n in order:
            result = one(root,n)
            results.append(result)
            print("benchmark",n,round(result["batches_per_second"],1),"batches/s",flush=True)
    summary = {}
    for n in (0,2,4,8):
        rows = [r for r in results if r["workers"]==n]
        summary[n] = {k:statistics.median(r[k] for r in rows) for k in rows[0] if k!="workers"}
    x,y = next(iter(make_loader("Validation",root=root)))
    example = dict(split="Validation",shape=list(x.shape),dtype=str(x.dtype),
                   x_first_12=x[0,:12].tolist(),y_first_12=y[0,:12].tolist())
    if torch.cuda.is_available():
        a,b = x.to("cuda"),y.to("cuda")
        torch.cuda.synchronize()
        if not torch.equal(a.cpu(),x) or not torch.equal(b.cpu(),y):
            raise ValueError("CUDA batch copy mismatch")
        example["cuda_verified"] = dict(device=str(a.device),shape=list(a.shape),dtype=str(a.dtype))
    return dict(context_length=512,batch_size=16,seed=42,shuffle=True,drop_last=False,
                warmup_batches=32,measured_batches=256,pin_memory=False,persistent_workers="workers > 0",
                memory="post-measurement process tree PSS (MiB), includes Python/runtime and mapped pages",
                cache="warm OS page cache after encoding/verification; no forced cache eviction",
                aggregation="median of three rounds per metric; times measure next(iterator) on CPU",
                runs=results,summary=summary,recommended_workers=max(summary,key=lambda n:summary[n]["tokens_per_second"]),
                example=example,wall_seconds=time.perf_counter()-start)


if __name__ == "__main__":
    print(json.dumps(benchmark(OUTPUT),indent=2))
