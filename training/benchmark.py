import argparse, gc
import torch
from model import MiniGPT
from data.pipeline.dataloader import make_loader
from .config import save,utilization,seed_all
from .optimizer import make_optimizer
from .trainer import update
from pathlib import Path

def measure(b,dtype):
    seed_all()
    model=MiniGPT().cuda()
    opt=make_optimizer(model)
    scaler=torch.amp.GradScaler("cuda") if dtype==torch.float16 else None
    it=iter(make_loader("Pilot",batch_size=b))
    rows=[]
    torch.cuda.reset_peak_memory_stats()
    for i in range(7):
        group=[next(it) for _ in range(64//b)]
        for attempt in range(12):
            row=update(model,opt,group,.0001,dtype,scaler)
            if row is not None: break
        else: raise FloatingPointError("repeated overflow")
        rows.append(row)
    seconds=sum(r["seconds"] for r in rows[2:])
    return dict(batch=b,precision=str(dtype),tokens_s=5*32768/seconds,first_s=rows[0]["seconds"],
                peak_mib=torch.cuda.max_memory_allocated()/2**20,utilization=utilization(),steps=rows)

def main(path):
    results=[]
    dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    for b in [16,32,64]:
        if b==64 and torch.cuda.mem_get_info()[0]<12*2**30: continue
        try:
            result=measure(b,dtype)
        except torch.cuda.OutOfMemoryError:
            result=dict(batch=b,error="OOM")
        except FloatingPointError as e:
            if dtype!=torch.bfloat16 or b!=16: raise
            dtype=torch.float16
            result=measure(b,dtype)
            result["fallback_reason"]=str(e)
        gc.collect()
        torch.cuda.empty_cache()
        results.append(result)
        print(b,result.get("tokens_s"),result.get("peak_mib"),flush=True)
    valid=[r for r in results if "tokens_s" in r and r["peak_mib"]<.85*torch.cuda.get_device_properties(0).total_memory/2**20]
    best=max(valid,key=lambda r:r["tokens_s"])
    save(path,dict(results=results,selected=best["batch"],precision=best["precision"]))

if __name__=="__main__":
    import sys
    main(Path(sys.argv[1]))
