import time
import torch

def stamp():
    torch.cuda.synchronize()
    return time.perf_counter()

def update(model,opt,batches,lr,dtype,scaler=None):
    n=sum(y.numel() for _,y in batches)
    opt.zero_grad(set_to_none=True)
    for group in opt.param_groups:
        group["lr"]=lr
    loss_sum=torch.zeros((),device="cuda")
    fwd=bwd=0.
    begin=stamp()
    for x,y in batches:
        t=stamp()
        x,y=x.cuda(),y.cuda()
        with torch.autocast("cuda",dtype=dtype):
            logits,loss=model(x,y)
        del logits
        if not torch.isfinite(loss):
            raise FloatingPointError("nonfinite loss")
        loss_sum+=loss.detach()*y.numel()
        scaled=loss*(y.numel()/n)
        fwd+=stamp()-t
        t=stamp()
        (scaled if scaler is None else scaler.scale(scaled)).backward()
        bwd+=stamp()-t
    if scaler is not None:
        scaler.unscale_(opt)
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=scaler is None)
    t=stamp()
    if scaler is None:
        opt.step()
    else:
        before=scaler.get_scale()
        scaler.step(opt)
        scaler.update()
        if scaler.get_scale()<before:
            return None
    step_time=stamp()-t
    if not torch.stack([torch.isfinite(p.detach().abs().amax()) for p in model.parameters()]).all():
        raise FloatingPointError("nonfinite weights")
    return dict(loss=(loss_sum/n).item(),tokens=n,grad_norm=norm.item(),lr=lr,
                forward_s=fwd,backward_s=bwd,optimizer_s=step_time,seconds=stamp()-begin)
