from pathlib import Path
import json, os, random, subprocess, time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(seed=42, epochs=1, effective_batch_size=64, context_length=512,
                max_lr=3e-4, min_lr=3e-5, warmup_ratio=.02, betas=[.9,.95], eps=1e-8,
                weight_decay=.1, max_grad_norm=1., num_workers=0, pin_memory=False, drop_last=False)

def seed_all():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

def now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

def atomic(path, content):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(content)
    os.replace(tmp,path)

def save(path, value):
    atomic(path,json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")

def append(path,value):
    with path.open("a") as out:
        out.write(json.dumps(value,ensure_ascii=False,allow_nan=False)+"\n")

def utilization():
    return int(subprocess.check_output(["nvidia-smi","--query-gpu=utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()[0])
