import heapq
import shutil
import time
from contextlib import ExitStack

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import BANDS, BATCH_ROWS, CANDIDATE_PART_ROWS, NUM_PERM, ROWS_PER_BAND, SEED, SHINGLE_WORDS, THRESHOLDS
from .exact_dedup import PROVENANCE
from .io_utils import add_columns, concat_parquet, guard_disk, ids_from_parts, log, lookup_ids, read_json, resources, write_json, writer
from .minhash_lsh import ShingleReader, enumerate_bands, native, prepare

PAIR_SCHEMA = pa.schema([('left_ordinal', pa.int64()), ('right_ordinal', pa.int64())])
SCORE_SCHEMA = PAIR_SCHEMA.append(pa.field('intersection', pa.uint32())).append(
    pa.field('union', pa.uint32())).append(pa.field('jaccard', pa.float64()))
SCORE_FIELD = pa.field('_dedup_jaccard', pa.float64())
SORT_LIMIT = 8 * 1024**2


def ordered_pairs(inputs, folder):
    size = sum(path.stat().st_size // 8 for path in inputs)
    if size <= SORT_LIMIT:
        pairs = np.concatenate([np.fromfile(path, dtype='u8') for path in inputs]) if inputs else np.empty(0, 'u8')
        pairs.sort()
        for begin in range(0, size, BATCH_ROWS):
            yield pairs[begin:begin+BATCH_ROWS]
        return
    runs = []
    try:
        for path in inputs:
            with path.open('rb') as handle:
                while len(chunk := np.fromfile(handle, dtype='u8', count=SORT_LIMIT)):
                    guard_disk(folder, chunk.nbytes)
                    chunk.sort()
                    run = folder / f'sort-{len(runs)}.bin'
                    chunk.tofile(run)
                    runs.append(run)
        from itertools import islice

        merged = heapq.merge(*(np.memmap(path, dtype='u8', mode='r') for path in runs))
        while len(batch := np.fromiter(islice(merged, BATCH_ROWS), dtype='u8')):
            yield batch
    finally:
        for path in runs:
            path.unlink(missing_ok=True)


def apply_edges(pairs, intersections, unions, representatives, similarities):
    earlier = (pairs & 0xffffffff).astype('i8')
    later = (pairs >> 32).astype('i8')
    # All edges arrive in increasing (later, earlier) order, across batches and partitions.
    for row in np.flatnonzero(intersections.astype('u8') * 100 >= unions.astype('u8') * THRESHOLDS[0]):
        x, y = earlier[row], later[row]
        numerator, denominator = int(intersections[row]), int(unions[row])
        for t, threshold in enumerate(THRESHOLDS):
            if 100 * numerator < threshold * denominator:
                break
            if representatives[t, y] == -1 and representatives[t, x] == -1:
                representatives[t, y] = x
                similarities[t, y] = numerator / denominator


def score_partitions(lib, meta, sketch_dirs, band_dirs, count, partitions, ordinals, work, output):
    checkpoint = work / 'score.json'
    if checkpoint.exists():
        return read_json(checkpoint)
    scores = work / 'scores'
    scores.mkdir(exist_ok=True)
    reps = np.full((len(THRESHOLDS), count), -1, dtype='i4')
    similarities = np.zeros(reps.shape, dtype='f8')
    verified = 0
    positive_pairs = [0] * len(THRESHOLDS)
    with ExitStack() as stack:
        reader = ShingleReader(stack, lib, sketch_dirs, meta)
        for partition in range(partitions):
            prefix = scores / f'p{partition:03d}'
            marker = prefix.with_suffix('.json')
            scored = prefix.with_suffix('.parquet')
            if marker.exists():
                part = read_json(marker)
                begin = partition * CANDIDATE_PART_ROWS
                part_reps = np.load(prefix.with_suffix('.reps.npy'))
                end = begin + part_reps.shape[1]
                reps[:, begin:end] = part_reps
                similarities[:, begin:end] = np.load(prefix.with_suffix('.sim.npy'))
            else:
                guard_disk(work)
                inputs = [folder / f'part-{partition}.bin' for folder in band_dirs]
                inputs = [path for path in inputs if path.exists()]
                rows, positives = 0, [0] * len(THRESHOLDS)
                previous = -1
                with writer(scored, SCORE_SCHEMA) as dst:
                    for pairs in ordered_pairs(inputs, scores):
                        if int(pairs[0]) <= previous or np.any(pairs[1:] <= pairs[:-1]):
                            raise RuntimeError(f'Pairs out of order or duplicated in partition {partition}')
                        previous = int(pairs[-1])
                        common, union = reader.score(pairs)
                        if np.any(union == 0):
                            raise RuntimeError('Short document in LSH candidates')
                        for index, threshold in enumerate(THRESHOLDS):
                            positives[index] += int(np.count_nonzero(common.astype('u8') * 100 >= union.astype('u8') * threshold))
                        dst.write_batch(pa.RecordBatch.from_arrays([
                            pa.array(ordinals[(pairs & 0xffffffff).astype('i8')]), pa.array(ordinals[(pairs >> 32).astype('i8')]),
                            pa.array(common), pa.array(union), pa.array(common / union)], schema=SCORE_SCHEMA))
                        apply_edges(pairs, common, union, reps, similarities)
                        rows += len(pairs)
                begin, end = partition * CANDIDATE_PART_ROWS, (partition + 1) * CANDIDATE_PART_ROWS
                np.save(prefix.with_suffix('.reps.npy'), reps[:, begin:end])
                np.save(prefix.with_suffix('.sim.npy'), similarities[:, begin:end])
                part = {'verified': rows, 'positive_pairs': positives}
                write_json(marker, part)
                if partition % 8 == 0 or partition + 1 == partitions:
                    log(f'Jaccard partition {partition + 1}/{partitions}, cumulative pairs {verified + rows:,}')
            verified += part['verified']
            positive_pairs = [a + b for a, b in zip(positive_pairs, part['positive_pairs'])]
    np.save(work / 'representatives.npy', reps)
    np.save(work / 'similarities.npy', similarities)
    for name, schema in [('scored_pairs', SCORE_SCHEMA), ('candidate_pairs', PAIR_SCHEMA)]:
        dst = output / f'{name}.parquet'
        if dst.exists() and pq.ParquetFile(dst).metadata.num_rows == verified:
            continue
        temp = dst.with_suffix('.tmp')
        with writer(temp, schema) as parquet:
            for part in sorted(scores.glob('p*.parquet')):
                guard_disk(work)
                for batch in pq.ParquetFile(part).iter_batches(batch_size=BATCH_ROWS, columns=schema.names):
                    parquet.write_batch(batch)
        temp.replace(dst)
        if pq.ParquetFile(dst).metadata.num_rows != verified:
            raise RuntimeError(f'{name} has unexpected row count')
    report = {'verified_pairs': verified, 'positive_pairs': positive_pairs}
    write_json(checkpoint, report)
    return report


def export_thresholds(paths, schema, sources, sizes, offsets, names, ordinals, work, output):
    reps = np.load(work / 'representatives.npy', mmap_mode='r')
    similarities = np.load(work / 'similarities.npy', mmap_mode='r')
    dupe_schema = pa.schema([*schema, *PROVENANCE, SCORE_FIELD], metadata=schema.metadata)
    ids = ids_from_parts(paths, offsets)
    part_dir = work / 'thresholds'
    part_dir.mkdir(exist_ok=True)
    arrays = np.r_[0, np.cumsum(sizes)]
    for shard, source in enumerate(sources):
        folder = part_dir / f'shard-{shard:02d}'
        folder.mkdir(exist_ok=True)
        if (folder / 'export.json').exists():
            continue
        guard_disk(work)
        begin = arrays[shard]
        with ExitStack() as stack:
            unique = [stack.enter_context(writer(folder / f't{t:03d}-unique.parquet', schema)) for t in THRESHOLDS]
            duplicates = [stack.enter_context(writer(folder / f't{t:03d}-duplicates.parquet', dupe_schema)) for t in THRESHOLDS]
            for batch in pq.ParquetFile(source).iter_batches(batch_size=BATCH_ROWS):
                end = begin + len(batch)
                for i in range(len(THRESHOLDS)):
                    local_reps = reps[i, begin:end]
                    keep = local_reps < 0
                    if keep.any():
                        unique[i].write_batch(batch.filter(pa.array(keep)))
                    removed = np.flatnonzero(~keep)
                    if len(removed):
                        rep_ordinals = ordinals[local_reps[removed]]
                        rep_ids, rep_shards = lookup_ids(ids, rep_ordinals)
                        cols = [pa.array(ordinals[begin + removed]), pa.array([names[shard]] * len(removed)),
                                pa.array(rep_ordinals), pa.array(rep_ids, type=pa.string()),
                                pa.array([names[n] for n in rep_shards]), pa.array(['near'] * len(removed)),
                                pa.array(similarities[i, begin + removed])]
                        duplicates[i].write_batch(add_columns(batch.take(pa.array(removed)), dupe_schema, cols))
                begin = end
        if begin != arrays[shard + 1]:
            raise RuntimeError(f'Unexpected near output row position for {source}')
        write_json(folder / 'export.json', {'processed_rows': int(begin - arrays[shard])})
        log(f'near threshold exports shard {shard + 1}/{len(sources)}')
    for index, t in enumerate(THRESHOLDS):
        dst = output / f't{t:03d}'
        dst.mkdir(exist_ok=True)
        removed = int(np.count_nonzero(reps[index] >= 0))
        for kind, output_schema, rows in [('unique', schema, len(ordinals) - removed), ('duplicates', dupe_schema, removed)]:
            path = dst / f'{kind}.parquet'
            if not path.exists():
                guard_disk(work)
                log(f'near assembling {dst.name}/{path.name}')
                concat_parquet(sorted(part_dir.glob(f'shard-*/t{t:03d}-{kind}.parquet')), path, output_schema)
            if pq.ParquetFile(path).metadata.num_rows != rows:
                raise RuntimeError(f'Unexpected row count in {path}')
    return [int(np.count_nonzero(row >= 0)) for row in reps]


def run(paths, offsets, names, schema, exact_dirs, exact_report, root, workers):
    start = time.monotonic()
    start_free = shutil.disk_usage(root).free
    work, output = root / 'intermediate' / 'near', root / 'near'
    work.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'report.json').exists():
        return read_json(output / 'report.json')
    sources = [folder / 'unique.parquet' for folder in exact_dirs]
    sizes = [pq.ParquetFile(path).metadata.num_rows for path in sources]
    exact_reps = np.load(root / 'intermediate/exact/representative.npy', mmap_mode='r')
    ordinals = np.flatnonzero(exact_reps < 0).astype('i8')
    if sum(sizes) != exact_report['unique_rows'] or sum(sizes) != len(ordinals):
        raise RuntimeError('Exact output and ordinal map disagree')
    library, sketch_dirs, keys, meta, sketches = prepare(sources, sizes, work, workers)
    lib = native(library)
    bands, partitions, ls = enumerate_bands(lib, keys, meta, work)
    scored = score_partitions(lib, meta, sketch_dirs, bands, len(ordinals), partitions, ordinals, work, output)
    candidates = sum(item['candidate_pairs'] for item in ls)
    if candidates != scored['verified_pairs']:
        raise RuntimeError('LSH and Jaccard candidate counts disagree')
    removed = export_thresholds(paths, schema, sources, sizes, offsets, names, ordinals, work, output)
    sig_count = sum(s['signatures'] for s in sketches)
    total_possible = sig_count * (sig_count - 1) // 2
    report = {'algorithm': ['word shingling', 'MinHash', 'LSH', 'exact Jaccard'],
              'parameters': {'shingle_words': SHINGLE_WORDS, 'seed': SEED, 'num_perm': NUM_PERM,
                             'bands': BANDS, 'rows_per_band': ROWS_PER_BAND},
              'input_files': len(paths), 'input_rows': len(ordinals), 'original_rows': int(offsets[-1]),
              'failed_documents': 0, 'skipped_documents': 0, 'short_documents_kept_without_signature': len(ordinals) - sig_count,
              'minhash_signatures': sig_count, 'total_shingles': sum(s['shingles'] for s in sketches),
              'shingle_count_bin_edges': [0, 1, 5, 16, 64, 256, 1024, 4096, 16384, None],
              'shards': sketches, 'lsh_bands': ls, 'lsh_buckets': sum(b['buckets'] for b in ls),
              'candidate_pairs': candidates, 'verified_pairs': candidates, 'possible_eligible_pairs': total_possible,
              'candidate_reduction': 1 - candidates / total_possible if total_possible else None,
              'start_free_disk_bytes': start_free, 'end_free_disk_bytes': shutil.disk_usage(root).free,
              'complete': True, 'resources': resources(start), 'thresholds': {}}
    for index, threshold in enumerate(THRESHOLDS):
        key = f't{threshold:03d}'
        kept = len(ordinals) - removed[index]
        dst = output / key
        summary = {'threshold': threshold / 100, 'input_files': len(paths), 'input_rows': len(ordinals),
                   'duplicates': removed[index], 'unique_rows': kept, 'retention': kept / len(ordinals),
                   'retention_from_original': kept / int(offsets[-1]), 'positive_pairs': scored['positive_pairs'][index],
                   'unique_bytes': (dst / 'unique.parquet').stat().st_size,
                   'duplicates_bytes': (dst / 'duplicates.parquet').stat().st_size,
                   'failed_documents': 0, 'skipped_documents': 0, 'complete': True}
        write_json(dst / 'report.json', summary)
        report['thresholds'][key] = summary
    write_json(output / 'report.json', report)
    return report
