import hashlib
import json
import os
from pathlib import Path

os.environ.setdefault("RAYON_NUM_THREADS", "12")
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "data/pretraining/fineweb/corpus"
OUT = ROOT / "data/tokenizer/bpe_8192"
EOT = "<|endoftext|>"
FILES = {"Pilot": ("train/pilot.parquet", 14670, 10002001),
         "Small": ("train/small.parquet", 143347, 100005086),
         "Base": ("train/base.parquet", 859011, 600001470),
         "Validation": ("validation.parquet", 2793, 2000246),
         "Test": ("test.parquet", 2676, 2005196)}
PARAMS = dict(algorithm="Byte-level BPE", vocab_size=8192, min_frequency=2,
              initial_alphabet_size=256, pre_tokenizer="ByteLevel", decoder="ByteLevel",
              add_prefix_space=False, use_regex=True, normalizer=None, special_tokens=[EOT],
              unk_token=None, post_processor=None, training_batch_documents=128,
              rayon_threads=int(os.environ["RAYON_NUM_THREADS"]))
EXAMPLES = ["Hello, world!", "antidisestablishmentarianism quokka", "AI, GPU and transformer",
            "f(x) = x² + π", "def f(x):\n\treturn x + 1", "你好，世界", "🙂🚀",
            "first line\r\nsecond line\n", "  a  b\tc  ", "literal "+EOT+" here",
            "é e\u0301", ""]


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    tmp.replace(path)


def load(path=None):
    tok = Tokenizer.from_file(str(path or OUT/"tokenizer.json"))
    tok.encode_special_tokens = True  # Treat a literal special-token spelling as webpage text.
    return tok
