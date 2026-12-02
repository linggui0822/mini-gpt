"""Precompute shingle checkpoints for finished exact shards while export continues."""
import time
from concurrent.futures import ProcessPoolExecutor

import pyarrow.parquet as pq

from .config import OUTPUT, SHARDS
from .io_utils import log, read_json
from .minhash_lsh import build, sketch_shard


def prepare_one(folder, source, number, library):
    destination = folder / f'shard-{number:02d}'
    if destination.exists():
        return
    temporary = folder / f'prefetch-{number:02d}'
    size = pq.ParquetFile(source).metadata.num_rows
    sketch_shard(source, size, number, temporary, library)
    # Creating an empty claim before renaming would race with the primary pipeline.
    # This auxiliary precompute only publishes while the pipeline's stage is exact.
    return temporary, destination


def main():
    reports = OUTPUT / 'reports'
    exact = OUTPUT / 'intermediate/exact'
    near = OUTPUT / 'intermediate/near'
    status = reports / 'status.json'
    library = build(near / 'build')
    submitted = set()
    jobs = []
    with ProcessPoolExecutor(max_workers=2) as pool:
        while read_json(status)['stage'] == 'exact' and not (reports / 'full-exit.txt').exists():
            for number in range(SHARDS - 1):
                if number in submitted:
                    continue
                shard = exact / f'shard-{number:02d}'
                if (shard / 'export.json').exists():
                    jobs.append(pool.submit(prepare_one, near, shard / 'unique.parquet', number, library))
                    submitted.add(number)
            for job in list(jobs):
                if job.done():
                    jobs.remove(job)
                    result = job.result()
                    if result is not None and read_json(status)['stage'] == 'exact':
                        temporary, destination = result
                        temporary.rename(destination)
                        log(f'published shingle checkpoint {destination.name}')
            time.sleep(2)


if __name__ == '__main__':
    main()
