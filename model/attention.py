import math
import torch
from torch import nn
from torch.nn import functional as F


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_heads, self.head_dim = cfg.n_heads, cfg.head_dim
        self.qkv = nn.Linear(cfg.d_model, 3*cfg.d_model, bias=cfg.bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.bias)

    def forward(self, x, backend="sdpa"):
        batch, length, width = x.shape
        q,k,v = self.qkv(x).chunk(3, dim=-1)
        q,k,v = (t.reshape(batch,length,self.n_heads,self.head_dim).transpose(1,2) for t in (q,k,v))
        if backend == "reference":
            scores = (q @ k.transpose(-1,-2)) / math.sqrt(self.head_dim)
            future = torch.ones(length,length,dtype=torch.bool,device=x.device).triu(1)
            weights = scores.masked_fill(future,float("-inf")).softmax(dim=-1)
            attended = weights @ v
        elif backend == "sdpa":
            attended = F.scaled_dot_product_attention(q,k,v,is_causal=True,dropout_p=0.0)
        else:
            raise ValueError(f"Unknown attention backend {backend}")
        return self.out_proj(attended.transpose(1,2).reshape(batch,length,width))
