import json
import resource
import shutil
import time

import pyarrow as pa
import pyarrow.parquet as pq

from .config import BATCH_ROWS, DISK_RESERVE


def log(message):
    print(f'{time.strftime("%Y-%m-%d %H:%M:%S %z")} {message}', flush=True)


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + '\n')
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def guard_disk(path, extra=0):
    available = shutil.disk_usage(path).free
    if available < DISK_RESERVE + extra:
        raise RuntimeError(f'{path}: {available} bytes free, need {DISK_RESERVE + extra}')


def resources(start):
    usage = [resource.getrusage(who) for who in (resource.RUSAGE_SELF, resource.RUSAGE_CHILDREN)]
    return {'wall_seconds': round(time.monotonic() - start, 3),
            'cpu_user_seconds': round(sum(x.ru_utime for x in usage), 3),
            'cpu_system_seconds': round(sum(x.ru_stime for x in usage), 3),
            'peak_single_process_rss_kib': max(x.ru_maxrss for x in usage)}


def writer(path, schema):
    return pq.ParquetWriter(path, schema, compression='zstd', compression_level=1)


def concat_parquet(inputs, output, schema):
    tmp = output.with_suffix('.parquet.tmp')
    with writer(tmp, schema) as dst:
        for path in inputs:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS):
                dst.write_batch(batch)
    tmp.replace(output)


def add_columns(batch, schema, columns):
    return pa.RecordBatch.from_arrays([*batch.columns, *columns], schema=schema)


def ids_from_parts(parts, offsets):
    arrays = [pq.read_table(path, columns=['id'])['id'] for path in parts]
    return arrays, offsets


def lookup_ids(ids, ordinals):
    import numpy as np
    import pyarrow.compute as pc

    arrays, offsets = ids
    locations = np.searchsorted(offsets[1:], ordinals, side='right')
    result = [None] * len(ordinals)
    for shard in np.unique(locations):
        positions = np.flatnonzero(locations == shard)
        values = pc.take(arrays[shard], pa.array(ordinals[positions] - offsets[shard])).to_pylist()
        for position, value in zip(positions, values):
            result[position] = value
    return result, locations


def acquire_lock(root):
    import fcntl

    root.mkdir(parents=True, exist_ok=True)
    handle = (root / '.pipeline.lock').open('a')
    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle
