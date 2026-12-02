from dataclasses import dataclass, asdict
import json
from pathlib import Path

ARTIFACTS = Path(__file__).resolve().parents[1] / "artifacts/model/mini_gpt_v1"


@dataclass(frozen=True)
class GPTConfig:
    architecture: str = "decoder_only_transformer"
    vocab_size: int = 8192
    context_length: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    head_dim: int = 64
    d_ff: int = 2048
    activation: str = "gelu"
    normalization: str = "layernorm"
    layer_norm_eps: float = 1e-5
    norm_position: str = "pre_norm"
    position_embedding: str = "learned_absolute"
    dropout: float = 0.0
    bias: bool = True
    lm_head_bias: bool = False
    weight_tying: bool = True
    eos_token_id: int = 0
    seed: int = 42

    def __post_init__(self):
        if self.d_model != self.n_heads*self.head_dim:
            raise ValueError("d_model must equal n_heads * head_dim")
        fixed = {"architecture":"decoder_only_transformer","activation":"gelu","normalization":"layernorm",
                 "norm_position":"pre_norm","position_embedding":"learned_absolute","dropout":0.,
                 "weight_tying":True,"lm_head_bias":False}
        for name, value in fixed.items():
            if getattr(self,name) != value:
                raise ValueError(f"Unsupported {name}")


def save_json(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(contents, ensure_ascii=False, indent=2)+"\n")
    tmp.replace(path)
