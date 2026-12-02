from pathlib import Path
import hashlib
import time

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "data/pretraining/fineweb/dedup/near/t085/unique.parquet"
OUT = ROOT / "data/pretraining/fineweb/corpus"
WORK = OUT.with_name(".corpus-sampling-42")
SEED = 42
ROWS = 14_800_603
BATCH = 2048
TARGETS = dict(validation=2_000_000, test=2_000_000, pilot=10_000_000,
               small=100_000_000, base=600_000_000)
PATHS = {k: (f"train/{k}.parquet" if k in ("pilot", "small", "base")
             else f"{k}.parquet") for k in TARGETS}


def rank(doc_id):
    if not doc_id:
        raise ValueError("Missing document ID")
    return hashlib.sha256(b"42\x00" + doc_id.encode("utf-8")).hexdigest()


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def progress(stage, n):
    print(time.strftime("%H:%M:%S"), stage, n, flush=True)
