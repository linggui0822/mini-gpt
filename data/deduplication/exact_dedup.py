import hashlib
import shutil
import time
import unicodedata
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import BATCH_ROWS
from .io_utils import add_columns, concat_parquet, guard_disk, ids_from_parts, log, lookup_ids, read_json, resources, write_json, writer

HASH_RECORD = np.dtype([('normalized', 'V32'), ('raw', 'V32'), ('ordinal', '<u4')])
PARTITIONS = 32
PROVENANCE = [('_dedup_ordinal', pa.int64()), ('_dedup_source_file', pa.string()),
              ('_dedup_representative_ordinal', pa.int64()), ('_dedup_representative_id', pa.string()),
              ('_dedup_representative_file', pa.string()), ('_dedup_type', pa.string())]


def digests(text):
    raw = hashlib.sha256(text.encode('utf-8')).digest()
    normalized = unicodedata.normalize('NFC', text.replace('\r\n', '\n').replace('\r', '\n')).strip()
    return hashlib.sha256(normalized.encode('utf-8')).digest() if normalized != text else raw, raw


def hash_shard(path, start, size, output):
    data_path = output / 'hashes.npy'
    index_path = output / 'index.json'
    if index_path.exists():
        return
    output.mkdir(parents=True, exist_ok=True)
    data = np.empty(size, dtype=HASH_RECORD)
    count = 0
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=['text']):
        for text in batch.column(0).to_pylist():
            if text is None:
                raise ValueError(f'Null text in {path} at ordinal {start + count}')
            normalized, raw = digests(text)
            data[count] = normalized, raw, start + count
            count += 1
    if count != size:
        raise ValueError(f'{path}: read {count} rows, expected {size}')
    keys = data.view('u1').reshape(-1, HASH_RECORD.itemsize)[:, 0] >> 3
    bounds = np.r_[0, np.cumsum(np.bincount(keys, minlength=PARTITIONS))]
    np.save(data_path, data[np.argsort(keys, kind='stable')])
    write_json(index_path, {'bounds': bounds.tolist()})
    log(f'exact hash {path.name}: {count:,} rows')


def group_hashes(shard_dirs, count, output):
    paths = [output / 'representative.npy', output / 'raw_duplicate.npy']
    done = output / 'group.json'
    if not done.exists():
        representative = np.full(count, -1, dtype=np.int32)
        raw_duplicate = np.zeros(count, dtype=bool)
        shards = [np.load(folder / 'hashes.npy', mmap_mode='r') for folder in shard_dirs]
        edges = [read_json(folder / 'index.json')['bounds'] for folder in shard_dirs]
        for partition in range(PARTITIONS):
            data = np.concatenate([shard[edge[partition]:edge[partition + 1]] for shard, edge in zip(shards, edges)])
            if not len(data):
                continue
            data.sort(order=['normalized', 'raw', 'ordinal'])
            norm, raw, ordinal = (data[k] for k in ('normalized', 'raw', 'ordinal'))
            same_norm = norm[1:] == norm[:-1]
            repeats = same_norm & (raw[1:] == raw[:-1])
            raw_duplicate[ordinal[1:][repeats]] = True
            starts = np.r_[0, np.flatnonzero(~same_norm) + 1]
            first = np.minimum.reduceat(ordinal, starts)
            reps = np.repeat(first, np.diff(np.r_[starts, len(data)]))
            overlaps = reps != ordinal
            representative[ordinal[overlaps]] = reps[overlaps]
            if (partition + 1) % 8 == 0:
                log(f'exact index partitions {partition + 1}/{PARTITIONS}')
        for path, array in zip(paths, (representative, raw_duplicate)):
            np.save(path, array)
        write_json(done, {'rows': count})
    return tuple(np.load(path, mmap_mode='r') for path in paths)


def write_shards(paths, dirs, offsets, names, schema, indices, ids):
    representative, raw_duplicate = indices
    dupe_schema = pa.schema([*schema, *PROVENANCE], metadata=schema.metadata)
    for number, (path, folder) in enumerate(zip(paths, dirs)):
        if (folder / 'export.json').exists():
            continue
        begin = offsets[number]
        with writer(folder / 'unique.parquet', schema) as unique, writer(folder / 'duplicates.parquet', dupe_schema) as duplicates:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS):
                end = begin + len(batch)
                reps = representative[begin:end]
                keep = reps < 0
                if keep.any():
                    unique.write_batch(batch.filter(pa.array(keep)))
                removed = np.flatnonzero(~keep)
                if len(removed):
                    rep_ord = reps[removed].astype('i8')
                    rep_ids, rep_shards = lookup_ids(ids, rep_ord)
                    columns = [pa.array(removed + begin), pa.array([names[number]] * len(removed)),
                               pa.array(rep_ord), pa.array(rep_ids, type=pa.string()),
                               pa.array([names[n] for n in rep_shards]),
                               pa.array(np.where(raw_duplicate[removed + begin], 'raw_exact', 'normalized_only'))]
                    duplicates.write_batch(add_columns(batch.take(pa.array(removed)), dupe_schema, columns))
                begin = end
        if begin != offsets[number + 1]:
            raise RuntimeError(f'Unexpected exact output row position for {path}')
        write_json(folder / 'export.json', {'rows_processed': int(begin - offsets[number])})
        log(f'exact export shard {number + 1}/{len(paths)}')
    return dupe_schema


def run(paths, offsets, names, schema, root, workers):
    start = time.monotonic()
    start_free = shutil.disk_usage(root).free
    output = root / 'exact'
    work = root / 'intermediate' / 'exact'
    output.mkdir(parents=True, exist_ok=True)
    work.mkdir(parents=True, exist_ok=True)
    dirs = [work / f'shard-{n:02d}' for n in range(len(paths))]
    if (output / 'report.json').exists():
        return dirs, read_json(output / 'report.json')
    count = int(offsets[-1])
    guard_disk(root, sum(path.stat().st_size for path in paths) * 3)
    with ProcessPoolExecutor(max_workers=min(workers, 4, len(paths))) as pool:
        tasks = [pool.submit(hash_shard, path, int(offsets[i]), int(offsets[i+1] - offsets[i]), dirs[i])
                 for i, path in enumerate(paths)]
        for task in tasks:
            task.result()
    indices = group_hashes(dirs, count, work)
    dupe_schema = write_shards(paths, dirs, offsets, names, schema, indices, ids_from_parts(paths, offsets))
    for kind, output_schema in [('unique', schema), ('duplicates', dupe_schema)]:
        dst = output / f'{kind}.parquet'
        if not dst.exists():
            log(f'exact assembling {kind}.parquet')
            concat_parquet([d / dst.name for d in dirs], dst, output_schema)
    total_dupes = int(np.count_nonzero(indices[0] >= 0))
    raw_dupes = int(np.count_nonzero(indices[1]))
    expected = {'unique': count - total_dupes, 'duplicates': total_dupes}
    for kind, rows in expected.items():
        if pq.ParquetFile(output / f'{kind}.parquet').metadata.num_rows != rows:
            raise RuntimeError(f'Unexpected exact output count for {kind}')
    report = {'algorithm': 'SHA-256', 'normalization': ['Unicode NFC', 'CRLF/CR to LF', 'strip outer whitespace'],
              'input_files': len(paths), 'input_rows': count, 'raw_exact_duplicates': raw_dupes,
              'normalized_only_duplicates': total_dupes - raw_dupes, 'total_duplicates': total_dupes,
              'unique_rows': expected['unique'], 'retention': expected['unique'] / count,
              'failed_documents': 0, 'skipped_documents': 0, 'complete': True,
              'input_bytes': sum(path.stat().st_size for path in paths),
              'unique_bytes': (output / 'unique.parquet').stat().st_size,
              'duplicates_bytes': (output / 'duplicates.parquet').stat().st_size,
              'start_free_disk_bytes': start_free, 'end_free_disk_bytes': shutil.disk_usage(root).free,
              'resources': resources(start)}
    write_json(output / 'report.json', report)
    log(f'exact complete: {expected["unique"]:,} unique / {count:,}')
    return dirs, report
