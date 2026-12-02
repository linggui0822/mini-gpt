import argparse, gc, itertools, json, math, shutil, statistics, sys, time
import torch
from model import MiniGPT
from data.pipeline.dataloader import make_loader
from tokenizer.config import load,sha
from .config import ROOT,DEFAULTS,save,now,append,utilization,seed_all,atomic
from .optimizer import make_optimizer
from .scheduler import rate
from .trainer import update
from .checkpoint import write,restore
from .evaluate import evaluate,generate
from .reporting import publish, render, lines

def run_training(run,split,bench,resume=None):
    seed_all()
    b=bench["selected"]
    accum=64//b
    dtype=torch.bfloat16 if bench["precision"]=="torch.bfloat16" else torch.float16
    loader=make_loader(split,batch_size=b)
    total=math.ceil(len(loader.dataset)/64)
    budget=len(loader.dataset)*512
    cfg=dict(**DEFAULTS,run_id=run.name,split=split,micro_batch=b,accumulation=accum,steps=total,
             token_budget=budget,precision=str(dtype))
    if not resume and (run/"config.json").exists(): raise FileExistsError(run)
    for d in ["logs","checkpoints","figures"]:
        (run/d).mkdir(parents=True,exist_ok=True)
    ck=run/"checkpoints"
    def fresh():
        m=MiniGPT().cuda()
        return m,make_optimizer(m),torch.amp.GradScaler("cuda") if dtype==torch.float16 else None
    model,opt,scaler=fresh()
    assert model.lm_head.weight is model.token_embedding.weight and load().get_vocab_size()==8192
    state=dict(step=0,consumed=0,micro_batches=0,epoch=0,epoch_generator=loader.generator.get_state(),
               config=cfg,history=[],valid=[],elapsed=0.)
    def cursor():
        loader.generator.set_state(state["epoch_generator"])
        it=iter(loader)
        for _ in range(state["micro_batches"]): next(it)
        return it
    if resume:
        state=restore(resume,model,opt,scaler)
        if cfg!=state["config"]: raise ValueError("resume config mismatch")
        for file,rows in [("training",state["history"]),("validation",state["valid"])]:
            atomic(run/"logs"/(file+".jsonl"),"".join(json.dumps(r)+"\n" for r in rows))
    else:
        save(run/"config.json",cfg)
        shutil.copytree(ROOT/"training",run/"source/training",ignore=shutil.ignore_patterns("__pycache__"))
        save(run/"manifest.json",dict(config=cfg,torch=torch.__version__,gpu=torch.cuda.get_device_name(0),
             binary_manifest=json.loads((ROOT/"data/pretraining/fineweb/tokenized/bpe_8192/manifest.json").read_text())["files"][split],
             initial_weight_origin="seed 42 random initialization",tokenizer_sha256=sha(ROOT/"data/tokenizer/bpe_8192/tokenizer.json")))
    it=cursor()
    history,valid=state["history"],state["valid"]
    milestones={round(total*p/100):p for p in (0,10,25,50,75,100)}
    val_every,ck_every=(100,100) if split=="Pilot" else (500,1000)
    start=time.perf_counter()-state["elapsed"]
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(state["step"]+(1 if resume else 0),total+1):
            if step==0:
                initial=next(iter(make_loader(split,batch_size=b)))
                with torch.no_grad(),torch.autocast("cuda",dtype=dtype):
                    _,loss=model(initial[0].cuda(),initial[1].cuda())
                row=dict(loss=loss.item(),lr=0.,grad_norm=0.,tokens_s=0.,tokens=0,seconds=0.)
            else:
                group=list(itertools.islice(it,accum))
                if not group: raise RuntimeError("early end of epoch")
                for _ in range(12):
                    row=update(model,opt,group,rate(step,total),dtype,scaler)
                    if row is not None: break
                else: raise FloatingPointError("repeated overflows")
                state["consumed"]+=row["tokens"]
                state["micro_batches"]+=len(group)
                row["tokens_s"]=row["tokens"]/row["seconds"]
            state["step"]=step
            elapsed=time.perf_counter()-start
            gpu=utilization() if step%10==0 or step in milestones else history[-1]["gpu_util"]
            window=[r["loss"] for r in history[-49:]]+[row["loss"]]
            duration=sum(r["seconds"] for r in history)+row["seconds"]
            avg=state["consumed"]/duration if duration else 0
            diag="已完成数值检查。" if step else "随机初始化基线，尚无更新。"
            if len(history)>=100:
                older=history[-100:-50]
                if statistics.mean(window)>1.08*statistics.mean(r["loss"] for r in older):
                    diag+=" 最近 50 步损失均值明显升高，请检查。"
                if statistics.mean(r["tokens_s"] for r in history[-50:])<.7*statistics.mean(r["tokens_s"] for r in older):
                    diag+=" 近期吞吐持续下降。"
            row.update(step=step,experiment=run.name,consumed=state["consumed"],total=total,budget=budget,
                       progress=100*step/total,mean50=statistics.mean(window),train_ppl=math.exp(row["loss"]),
                       average_tokens_s=avg,gpu_util=gpu,gpu_mib=torch.cuda.max_memory_allocated()/2**20,
                       elapsed=elapsed,eta_seconds=(budget-state["consumed"])/avg if avg else None,
                       timestamp=now(),diagnosis=diag)
            history.append(row)
            append(run/"logs/training.jsonl",row)
            if step%10==0 or step==total:
                print(json.dumps(row,ensure_ascii=False),flush=True)
            validation=step%val_every==0 or step==total
            if validation:
                v=evaluate(model,dtype,min(32,b))
                if not math.isfinite(v): raise FloatingPointError("validation loss nonfinite")
                best=not valid or v<min(r["loss"] for r in valid)
                valid.append(dict(step=step,loss=v,perplexity=math.exp(v),consumed=state["consumed"],timestamp=now()))
                append(run/"logs/validation.jsonl",valid[-1])
                if len(valid)>=3 and valid[-1]["loss"]>valid[-2]["loss"]>valid[-3]["loss"]:
                    row["diagnosis"]+=" 连续两轮验证恶化，需复核泛化表现。"
            if "下降。" in row["diagnosis"] or "检查。" in row["diagnosis"].replace("数值检查。","") or "恶化" in row["diagnosis"]:
                append(run/"logs/warnings.jsonl",row)
            if validation or step in milestones:
                samples=generate(model,dtype) if step in milestones else None
                publish(run,row,history,valid,milestones.get(step),samples)
            state["elapsed"]=time.perf_counter()-start
            if validation and best: write(ck/"best.pt",model,opt,scaler,state)
            if step and step%ck_every==0:
                path=ck/f"step_{step:06}.pt"
                write(path,model,opt,scaler,state)
                for old in sorted(ck.glob("step_*.pt"))[:-2]: old.unlink()
                if split=="Pilot" and step==100 and not resume:
                    # Real restart at the next unconsumed microbatch; compare the cursor before proceeding.
                    expected=next(it)
                    del model,opt,scaler
                    gc.collect()
                    model,opt,scaler=fresh()
                    state=restore(path,model,opt,scaler)
                    history,valid=state["history"],state["valid"]
                    it=cursor()
                    actual=next(it)
                    assert all(torch.equal(a,z) for a,z in zip(actual,expected))
                    it=itertools.chain([actual],it)
                    save(run/"restart_check.json",dict(step=step,next_microbatch_matches=True))
        assert state["consumed"]==budget and next(it,None) is None
        write(ck/"final.pt",model,opt,scaler,state)
        torch.save(model.state_dict(),ck/"weights.tmp")
        (ck/"weights.tmp").replace(ck/"weights.pt")
        report=dict(config=cfg,initial=history[0],last=history[-1],validation=valid,best=min(valid,key=lambda r:r["loss"]),
                    elapsed=time.perf_counter()-start,base_train_only_estimate_s=708280832/history[-1]["average_tokens_s"])
        render(run,history,valid,lines(run/"logs/generations.jsonl"),final=report)
        save(run/"report.json",report)
    except Exception as exc:
        save(run/"logs/error.json",dict(error=repr(exc),step=state["step"],consumed=state["consumed"],
             latest=history[-1] if history else {},available_checkpoints=[p.name for p in ck.glob("*.pt")],timestamp=now()))
        raise

if __name__=="__main__":
    from pathlib import Path
    p=argparse.ArgumentParser()
    p.add_argument("split",choices=["Pilot","Base"])
    p.add_argument("run",type=Path)
    p.add_argument("--benchmark",type=Path,required=True)
    p.add_argument("--resume",type=Path)
    a=p.parse_args()
    run_training(a.run,a.split,json.loads(a.benchmark.read_text()),a.resume)
