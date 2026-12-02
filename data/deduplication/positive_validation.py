"""Build a threshold-balanced, LSH-enriched real-document regression sample."""
import argparse
import ctypes as ct
import subprocess
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import BATCH_ROWS, INPUT, OUTPUT, ROWS, SEED
from .io_utils import acquire_lock, log, read_json, write_json, writer
from .minhash_lsh import ShingleReader, build, native
from .pipeline import execute, inspect
from .validation import compare_sample


def choose_rows(scores):
    doc1, doc2, common, union = [col.to_numpy() for col in pq.read_table(
        scores, columns=['left_ordinal', 'right_ordinal', 'intersection', 'union']).columns]
    return choose_from_pairs(doc1, doc2, common, union)


def choose_from_pairs(doc1, doc2, common, union):
    numerator, denominator = common.astype('u8') * 100, union.astype('u8')
    rng = np.random.default_rng(SEED)
    selected = set()
    counts = {}
    for lower, upper in [(90, 101), (85, 90), (80, 85), (0, 80)]:
        indices = np.flatnonzero((numerator >= lower * denominator) & (numerator < upper * denominator))
        added_pairs = 0
        for index in rng.permutation(indices):
            x, y = int(doc1[index]), int(doc2[index])
            if x in selected or y in selected:
                continue
            selected.update((x, y))
            added_pairs += 1
            if added_pairs == 100:
                break
        counts[f'{lower}-{upper}'] = added_pairs
    while len(selected) < 1000:
        selected.add(int(rng.integers(ROWS)))
    return np.array(sorted(selected), dtype='i8'), counts


def independent_pairs(full_output, staging):
    work = full_output / 'intermediate/near'
    shards = sorted(work.glob('shard-*'))
    meta = np.load(work / 'meta.npy', mmap_mode='r')
    ordinals = np.flatnonzero(np.load(full_output / 'intermediate/exact/representative.npy', mmap_mode='r') < 0)
    source = Path(__file__).with_name('validation_prefix.cpp')
    dll = staging / 'prefix.so'
    subprocess.run(['g++', '-std=c++17', '-O3', '-shared', '-fPIC', str(source), '-o', str(dll)], check=True)
    prefix = ct.CDLL(str(dll)).document_keys
    prefix.argtypes = [ct.c_void_p, ct.c_size_t, ct.c_void_p, ct.c_void_p]
    prefix.restype = None
    with ExitStack() as stack:
        reader = ShingleReader(stack, native(build(work / 'build')), shards, meta)
        keys = np.empty(len(meta), dtype='u8')
        prefix(meta.ctypes.data, len(meta), reader.addresses, keys.ctypes.data)
        log('independent validation: scanned canonical prefixes')
        order = np.argsort(keys, kind='stable')
        ordered_keys = keys[order]
        same = (ordered_keys[:-1] == ordered_keys[1:]) & (ordered_keys[1:] != 0)
        starts = np.flatnonzero(same & np.r_[True, ~same[:-1]])
        ends = np.flatnonzero(same & np.r_[~same[1:], True]) + 2
        rng = np.random.default_rng(SEED)
        pair_groups = []
        for group in rng.permutation(len(starts))[:16000]:
            rows = order[starts[group]:ends[group]]
            for step in (1, 2, 3):
                if len(rows) > step:
                    n = min(16, len(rows) - step)
                    chosen = rng.choice(len(rows) - step, size=n, replace=False)
                    pair_groups.append((rows[chosen], rows[chosen + step]))
        left = np.concatenate([group[0] for group in pair_groups])
        right = np.concatenate([group[1] for group in pair_groups])
        pairs = (right.astype('u8') << 32) | left.astype('u8')
        common, union = reader.score(pairs)
        log(f'independent validation: exactly scored {len(pairs):,} equal-prefix pairs')
    return choose_from_pairs(ordinals[left], ordinals[right], common, union)


def build_sample(paths, scores, root, independent):
    destination = root / 'input'
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'sample.json'
    if marker.exists():
        return read_json(marker)
    selected, counts = independent_pairs(scores, destination) if independent else choose_rows(scores)
    targets, offset = [], 0
    for path in paths:
        source = pq.ParquetFile(path)
        end_offset = offset + source.metadata.num_rows
        local = selected[np.searchsorted(selected, offset):np.searchsorted(selected, end_offset)] - offset
        offset = end_offset
        if not len(local):
            continue
        bounds = np.r_[0, np.cumsum([source.metadata.row_group(g).num_rows for g in range(source.num_row_groups)])]
        groups = np.searchsorted(bounds[1:], local, side='right')
        target = destination / path.name
        with writer(target, source.schema_arrow) as out:
            for group in np.unique(groups):
                rows = local[groups == group] - bounds[group]
                begin = 0
                for batch in source.iter_batches(row_groups=[int(group)], batch_size=BATCH_ROWS):
                    end = begin + len(batch)
                    subset = rows[np.searchsorted(rows, begin):np.searchsorted(rows, end)] - begin
                    if len(subset):
                        out.write_batch(batch.take(pa.array(subset)))
                    begin = end
                    if end > rows[-1]:
                        break
        targets.append(target.name)
    method = 'word-prefix groups, selected by exact Jaccard before the LSH comparison' if independent else 'LSH-enriched, conditioned on previously emitted scores'
    info = {'method': method,
            'seed': SEED, 'pairs_by_jaccard_percent_interval': counts,
            'ordinals': selected.tolist(), 'target_files': targets}
    write_json(marker, info)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--scores', type=Path, default=OUTPUT / 'near/scored_pairs.parquet')
    parser.add_argument('--output', type=Path, default=OUTPUT / 'intermediate/samples/n1000-lsh-enriched')
    parser.add_argument('--independent', action='store_true', help='Use canonical prefixes instead of the LSH candidates')
    args = parser.parse_args()
    source, manifest = inspect(args.input)
    with acquire_lock(args.output / 'input'):
        sample = build_sample(source, OUTPUT if args.independent else args.scores, args.output, args.independent)
    targets = [args.output / 'input' / name for name in sample['target_files']]
    execute(targets, args.output, 4, {'source': manifest, 'sample': sample})
    compare_sample(targets, args.output)


if __name__ == '__main__':
    main()
