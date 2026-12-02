from torch import nn


class FeedForward(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.expand = nn.Linear(cfg.d_model,cfg.d_ff,bias=cfg.bias)
        self.activation = nn.GELU()
        self.out_proj = nn.Linear(cfg.d_ff,cfg.d_model,bias=cfg.bias)

    def forward(self, x):
        return self.out_proj(self.activation(self.expand(x)))
