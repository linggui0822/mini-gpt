import gc
import hashlib
import math
import platform
import sys
import time
import unittest
from dataclasses import asdict
import torch
from data.pipeline.dataloader import make_loader
from . import MiniGPT
from .config import ARTIFACTS, save_json
from .inspect_model import describe
from .tests.test_model import ModelTests


def fingerprint(model):
    h = hashlib.sha256()
    for p in model.parameters():
        h.update(p.detach().cpu().contiguous().numpy().data)
    return h.hexdigest()


def real_batch(model,batch_size,device):
    cuda = device.type=="cuda"
    x,y = next(iter(make_loader("Pilot",batch_size=batch_size,context_length=512,seed=42)))
    model.zero_grad(set_to_none=True)
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    x,y = x.to(device),y.to(device)
    def stamp():
        if cuda:
            torch.cuda.synchronize()
        return time.perf_counter()
    mixed = cuda and batch_size>1
    start = stamp()
    with torch.autocast(device.type,dtype=torch.float16,enabled=mixed):
        logits,loss = model(x,y)
    end_fwd = stamp()
    loss.backward()
    end_bwd = stamp()
    peak = torch.cuda.max_memory_allocated() if cuda else None
    reserved = torch.cuda.max_memory_reserved() if cuda else None
    if not torch.isfinite(loss) or not torch.isfinite(logits).all() or logits.shape!=(*x.shape,8192):
        raise RuntimeError("Invalid forward output")
    norms = {}
    for name,p in model.named_parameters():
        if p.grad is None or p.grad.shape!=p.shape:
            raise RuntimeError("Missing or malformed gradient: "+name)
        norm = p.grad.norm().item()
        if not math.isfinite(norm) or norm<=0:
            raise RuntimeError("Nonfinite or all-zero gradient: "+name)
        norms[name] = norm
    return dict(batch_size=batch_size,context_length=x.shape[1],device=str(device),input=str(x.dtype),
                x_shape=list(x.shape),y_shape=list(y.shape),logits_shape=list(logits.shape),
                precision="FP32 parameters, FP16 autocast" if mixed else "FP32",
                logits_dtype=str(logits.dtype),loss_dtype=str(loss.dtype),loss=loss.item(),
                eos_targets=(y==0).sum().item(),gradient_tensors=len(norms),
                grad_shapes_match=True,all_gradient_norms_finite_nonzero=True,gradient_norms=norms,
                cuda_peak_allocated_bytes=peak,cuda_peak_reserved_bytes=reserved,
                forward_seconds=end_fwd-start,backward_seconds=end_bwd-end_fwd)


def main():
    start = time.perf_counter()
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(ModelTests)
    names = [t.id() for t in suite]
    result = unittest.TextTestRunner(verbosity=2,stream=sys.stdout).run(suite)
    if not result.wasSuccessful():
        raise RuntimeError("Model tests failed")
    model = MiniGPT().train()
    save_json(ARTIFACTS/"config.json",asdict(model.config))
    save_json(ARTIFACTS/"architecture_report.json",describe(model))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    digest = fingerprint(model)
    model.to(device)
    if model.lm_head.weight is not model.token_embedding.weight:
        raise RuntimeError("Weight tying lost during device transfer")
    is_cuda = device.type=="cuda"
    report = dict(environment=dict(host=platform.node(),os=platform.platform(),python=platform.python_version(),
                  torch=torch.__version__,cuda_build=torch.version.cuda,
                  gpu=torch.cuda.get_device_name(device) if is_cuda else None,
                  free_total_cuda_bytes_before_batches=torch.cuda.mem_get_info() if is_cuda else None),
                  tests={name:"passed" for name in names},metrics=ModelTests.metrics,real_batches=[],
                  optimizer_steps=0,uniform_loss=math.log(8192),limitations=[
                  "SDPA implementation selected by PyTorch; specific CUDA kernel not profiled.",
                  "Synchronized single-batch smoke timings, including first-use overhead."],anomalies=[])
    for b in ([1,16] if is_cuda else [1]):
        try:
            row = real_batch(model,b,device)
            report["real_batches"].append(row)
            print(b,row["loss"],row["cuda_peak_allocated_bytes"],flush=True)
        except torch.cuda.OutOfMemoryError as exc:
            if b==1:
                raise
            report["anomalies"].append(f"B={b} GPU memory limit: {exc}")
        model.zero_grad(set_to_none=True)
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()
    report["parameter_sha256_before"] = digest
    report["parameter_sha256_after"] = fingerprint(model)
    if digest!=report["parameter_sha256_after"]:
        raise RuntimeError("Weights changed during verification")
    report["wall_seconds"] = time.perf_counter()-start
    save_json(ARTIFACTS/"verification_report.json",report)


if __name__ == "__main__":
    main()
