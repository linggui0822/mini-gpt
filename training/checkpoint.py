import os,random
import numpy as np
import torch

def write(path,model,opt,scaler,state):
    tmp=path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),
               scaler=scaler.state_dict() if scaler else None,scheduler={"successful_steps":state["step"]},
               state=state,python_rng=random.getstate(),numpy_rng=np.random.get_state(),
               torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state()),tmp)
    os.replace(tmp,path)

def restore(path,model,opt,scaler):
    ck=torch.load(path,map_location="cpu",weights_only=False)
    model.load_state_dict(ck["model"])
    opt.load_state_dict(ck["optimizer"])
    if scaler: scaler.load_state_dict(ck["scaler"])
    random.setstate(ck["python_rng"])
    np.random.set_state(ck["numpy_rng"])
    torch.set_rng_state(ck["torch_rng"])
    torch.cuda.set_rng_state(ck["cuda_rng"])
    assert ck["scheduler"]["successful_steps"]==ck["state"]["step"]
    return ck["state"]
