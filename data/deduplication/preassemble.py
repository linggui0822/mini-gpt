"""Assemble a later threshold on SSD while the main run writes another threshold."""
import argparse
import os
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import OUTPUT, THRESHOLDS
from .io_utils import concat_parquet, guard_disk, log


def preassemble(root, threshold):
    tag = f't{threshold:03d}'
    work = root / 'intermediate/near'
    staging = work / 'preassembled' / tag
    staging.mkdir(parents=True, exist_ok=True)
    target = root / 'near' / tag
    reps = np.load(work / 'representatives.npy', mmap_mode='r')[THRESHOLDS.index(threshold)]
    duplicates = int(np.count_nonzero(reps >= 0))
    parts = sorted((work / 'thresholds').glob('shard-*'))
    if not parts or any(not (part / 'export.json').exists() for part in parts):
        raise RuntimeError('Threshold parts are incomplete')
    for kind, count in [('unique', len(reps) - duplicates), ('duplicates', duplicates)]:
        output = target / f'{kind}.parquet'
        if output.exists():
            continue
        sources = [part / f'{tag}-{kind}.parquet' for part in parts]
        files = [pq.ParquetFile(path) for path in sources]
        if sum(f.metadata.num_rows for f in files) != count:
            raise RuntimeError(f'{tag} {kind}: parts and decisions disagree')
        guard_disk(staging, sum(path.stat().st_size for path in sources))
        path = staging / output.name
        if not path.exists():
            log(f'{tag}: assembling {kind} on SSD')
            concat_parquet(sources, path, files[0].schema_arrow)
        if pq.ParquetFile(path).metadata.num_rows != count:
            raise RuntimeError(f'{path}: wrong SSD output row count')
        target.mkdir(parents=True, exist_ok=True)
        guard_disk(target, path.stat().st_size)
        temporary = target / f'.{kind}.preassembly-{os.getpid()}.tmp'
        try:
            log(f'{tag}: copying completed {kind} from SSD to data disk')
            shutil.copyfile(path, temporary)
            if pq.ParquetFile(temporary).metadata.num_rows != count:
                raise RuntimeError(f'{temporary}: wrong copied row count')
            try:
                # Do not replace a threshold file if the main pipeline already published it.
                os.link(temporary, output)
            except FileExistsError:
                log(f'{tag}: {kind} already published by main pipeline')
            else:
                log(f'{tag}: published verified {kind}')
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=OUTPUT)
    parser.add_argument('--threshold', type=int, choices=THRESHOLDS, default=90)
    args = parser.parse_args()
    preassemble(args.root, args.threshold)


if __name__ == '__main__':
    main()
