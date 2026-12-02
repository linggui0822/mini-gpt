import torch

def make_optimizer(model):
    groups=[{"params":[p for p in model.parameters() if p.ndim>=2],"weight_decay":.1},
            {"params":[p for p in model.parameters() if p.ndim<2],"weight_decay":0.}]
    return torch.optim.AdamW(groups,lr=.0003,betas=(.9,.95),eps=1e-8)
