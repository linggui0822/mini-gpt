from torch import nn
from .attention import CausalSelfAttention
from .feedforward import FeedForward


class TransformerBlock(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model,eps=cfg.layer_norm_eps)
        self.attention = CausalSelfAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model,eps=cfg.layer_norm_eps)
        self.ffn = FeedForward(cfg)

    def forward(self, x, backend="sdpa"):
        x = x + self.attention(self.ln1(x),backend)
        return x + self.ffn(self.ln2(x))
