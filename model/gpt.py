import math
import torch
from torch import nn
from torch.nn import functional as F
from .config import GPTConfig
from .block import TransformerBlock


class MiniGPT(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        c = self.config = config or GPTConfig()
        self.token_embedding = nn.Embedding(c.vocab_size,c.d_model)
        self.position_embedding = nn.Embedding(c.context_length,c.d_model)
        self.blocks = nn.ModuleList(TransformerBlock(c) for _ in range(c.n_layers))
        self.final_norm = nn.LayerNorm(c.d_model,eps=c.layer_norm_eps)
        self.lm_head = nn.Linear(c.d_model,c.vocab_size,bias=False,device="meta")
        self.lm_head.weight = self.token_embedding.weight
        self._initialize()

    @torch.no_grad()
    def _initialize(self):
        gen = torch.Generator(device=self.token_embedding.weight.device).manual_seed(self.config.seed)
        residual = {projection for block in self.blocks for projection in
                    (block.attention.out_proj,block.ffn.out_proj)}
        for module in self.modules():
            if module is self.lm_head:
                continue
            if isinstance(module,(nn.Linear,nn.Embedding)):
                std = 0.02/math.sqrt(2*self.config.n_layers) if module in residual else 0.02
                nn.init.normal_(module.weight,std=std,generator=gen)
                if getattr(module,"bias",None) is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module,nn.LayerNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)

    def _validate_ids(self, ids, name):
        if ids.dtype != torch.long:
            raise TypeError(f"{name} must be torch.long")
        if ids.ndim != 2 or ids.shape[0]<1 or not 1<=ids.shape[1]<=self.config.context_length:
            raise ValueError(f"Invalid {name} shape {tuple(ids.shape)}")
        if torch.any((ids<0) | (ids>=self.config.vocab_size)):
            raise ValueError(f"{name} outside vocabulary")

    def forward(self, input_ids, targets=None, *, backend="sdpa"):
        self._validate_ids(input_ids,"input_ids")
        if targets is not None:
            if targets.shape!=input_ids.shape or targets.device!=input_ids.device:
                raise ValueError("Targets must match input shape and device")
            self._validate_ids(targets,"targets")
        positions = torch.arange(input_ids.shape[1],device=input_ids.device)
        x = self.token_embedding(input_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x,backend)
        logits = self.lm_head(self.final_norm(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0,1),targets.reshape(-1))
        return logits,loss
