import json
import platform
import tempfile
import time
from pathlib import Path
import pyarrow
import pyarrow.parquet as pq
import tokenizers
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from .config import CORPUS, EOT, EXAMPLES, FILES, OUT, PARAMS, ROOT, load, sha, write_json


def main():
    if OUT.exists():
        raise FileExistsError(OUT)
    start = time.perf_counter()
    filename, expected, _ = FILES["Pilot"]
    path = CORPUS/filename
    digest = sha(path)
    if digest != json.loads((CORPUS/"manifest.json").read_text())["files"]["pilot"]["sha256"]:
        raise ValueError("Pilot SHA-256 does not match corpus manifest")
    pf = pq.ParquetFile(path)
    if pf.metadata.num_rows != expected:
        raise ValueError("Pilot size mismatch")
    count = 0
    def batches():
        nonlocal count
        for batch in pf.iter_batches(batch_size=128, columns=["text"]):
            if batch.column(0).null_count:
                raise ValueError("Null training text")
            count += len(batch)
            if count % 2048 == 0 or count == expected:
                print("Pilot documents read", count, flush=True)
            yield batch.column(0).to_pylist()
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(vocab_size=8192, min_frequency=2, special_tokens=[EOT],
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=True)
    train_start = time.perf_counter()
    tok.train_from_iterator(batches(), trainer=trainer, length=expected)
    training_seconds = time.perf_counter()-train_start
    if count != expected:
        raise ValueError("Incomplete training input")
    tok.encode_special_tokens = True
    with tempfile.TemporaryDirectory(dir=OUT.parent) as directory:
        stage = Path(directory)/OUT.name
        stage.mkdir()
        tok.save(str(stage/"tokenizer.json"))
        tok.model.save(str(stage))
        loaded = load(stage/"tokenizer.json")
        for s in EXAMPLES:
            a,b = tok.encode(s),loaded.encode(s)
            if (a.ids,a.tokens) != (b.ids,b.tokens):
                raise ValueError("Serialization mismatch")
        model = json.loads((stage/"tokenizer.json").read_text())["model"]
        size = tok.get_vocab_size()
        params = dict(PARAMS, actual_vocab_size=size, merges=len(model["merges"]),
                      special_token_id=tok.token_to_id(EOT), ordinary_text_encode_special_tokens=True)
        if size < 8192:
            params["shortfall_reason"] = "Trainer exhausted eligible pairs at min_frequency=2"
        write_json(stage/"config.json", params)
        write_json(stage/"manifest.json", dict(source=str(path.relative_to(ROOT)), source_sha256=digest,
                   documents=count, training_parameters=params, training_seconds=training_seconds,
                   training_command_seconds=time.perf_counter()-start, python=platform.python_version(),
                   pyarrow=pyarrow.__version__, tokenizers=tokenizers.__version__,
                   sha256={p.name:sha(p) for p in sorted(stage.iterdir())},
                   pre_save_reload_examples_passed=len(EXAMPLES)))
        stage.rename(OUT)
    print("Training complete", count, size, training_seconds, flush=True)


if __name__ == "__main__":
    main()
