import json
from .config import EOT, EXAMPLES, OUT, load


def byte_symbols():
    visible = list(range(33,127))+list(range(161,173))+list(range(174,256))
    mapping = {b:chr(b) for b in visible}
    for i,b in enumerate(b for b in range(256) if b not in visible):
        mapping[b] = chr(256+i)
    return mapping


def inspect():
    tok = load()
    model = json.loads((OUT/"tokenizer.json").read_text())["model"]
    examples = []
    for s in EXAMPLES:
        enc = tok.encode(s)
        examples.append(dict(text=s,tokens=enc.tokens,ids=enc.ids,decoded=tok.decode(enc.ids)))
    return dict(vocab_size=tok.get_vocab_size(), special_token={EOT:tok.token_to_id(EOT)},
                byte_alphabet=[dict(byte=b,symbol=s,id=tok.token_to_id(s))
                               for b,s in sorted(byte_symbols().items())],
                first_30_merges=model["merges"][:30],examples=examples)


if __name__ == "__main__":
    print(json.dumps(inspect(),ensure_ascii=False,indent=2))
