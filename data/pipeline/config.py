from pathlib import Path
import hashlib
import json
from tokenizer.config import load

ROOT = Path(__file__).resolve().parents[2]
FINEWEB = ROOT / "data/pretraining/fineweb"
CORPUS = FINEWEB / "corpus"
OUTPUT = FINEWEB / "tokenized/bpe_8192"
MODEL = ROOT / "data/tokenizer/bpe_8192/tokenizer.json"
MODEL_SHA = "9ca5a4fac0c1000757674925b54606a1751bd0f574f86eeced009956816949a4"
FILES = {"Pilot":"train/pilot", "Small":"train/small", "Base":"train/base",
         "Validation":"validation", "Test":"test"}
CONTEXT = 512
DTYPE = "<u2"
EOS = 0
VOCAB = 8192


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def checked_tokenizer():
    if sha(MODEL) != MODEL_SHA:
        raise ValueError("Tokenizer SHA-256 mismatch")
    tok = load()
    if tok.token_to_id("<|endoftext|>") != EOS or tok.get_vocab_size() != VOCAB or EOS in tok.encode("<|endoftext|>").ids:
        raise ValueError("Tokenizer configuration mismatch")
    return tok


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2)+"\n")
