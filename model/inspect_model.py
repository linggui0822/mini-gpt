from dataclasses import asdict
import json
from . import MiniGPT
from .config import ARTIFACTS, save_json


def describe(model):
    c = model.config
    count = lambda m: sum(p.numel() for p in m.parameters())
    groups = dict(token_embedding=count(model.token_embedding),position_embedding=count(model.position_embedding),
                  blocks=[{name:count(module) for name,module in block.named_children()} for block in model.blocks],
                  final_norm=count(model.final_norm),lm_head_additional=0)
    return dict(structure=str(model),config=asdict(c),groups=groups,unique_parameters=count(model),
                parameters={k:list(v.shape) for k,v in model.named_parameters()},
                tied_parameter="lm_head.weight is token_embedding.weight",
                tying_verified=model.lm_head.weight is model.token_embedding.weight,
                dimensions={"input":["B","T"],"embedding":["B","T",c.d_model],
                "qkv_joint":["B","T",3*c.d_model],"q_k_v_each":["B","T",c.d_model],
                "heads_each":["B",c.n_heads,"T",c.head_dim],"reference_scores":["B",c.n_heads,"T","T"],
                "attention_output_heads":["B",c.n_heads,"T",c.head_dim],"concatenation_and_projection":["B","T",c.d_model],
                "ffn_hidden":["B","T",c.d_ff],"logits":["B","T",c.vocab_size]},
                initialization=dict(seed=c.seed,linear_embedding_std=.02,
                residual_output_std=.02/(2*c.n_layers)**.5,bias=0,layernorm_weight=1,layernorm_bias=0,
                shared_weight_initialized_once=True))


def main():
    model = MiniGPT()
    report = describe(model)
    save_json(ARTIFACTS/"config.json",asdict(model.config))
    save_json(ARTIFACTS/"architecture_report.json",report)
    print(json.dumps(report["groups"]),report["unique_parameters"])


if __name__ == "__main__":
    main()
