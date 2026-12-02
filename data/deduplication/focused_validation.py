"""Enrich a real-document benchmark without choosing documents from LSH results."""
import argparse
from pathlib import Path
from urllib.parse import urlsplit

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .config import BATCH_ROWS, SEED
from .io_utils import acquire_lock, read_json, write_json, writer
from .pipeline import execute
from .shingling import canonical_words
from .validation import compare_sample


PREFIX_WORDS = 8
FOCUS_ROWS = 800
TOTAL_ROWS = 1000


def grouping_key(text, url, group_by):
    if group_by == 'url':
        try:
            uri = urlsplit(url)
        except ValueError:
            return None
        return (uri.netloc.lower().removeprefix('www.'), uri.path.rstrip('/'))
    front = text[:2048]
    if len(text) > 2048:
        parts = front.rsplit(maxsplit=1)
        front = parts[0] if len(parts) == 2 else ''
    start = canonical_words(front).split(maxsplit=PREFIX_WORDS)
    return tuple(start[:PREFIX_WORDS]) if len(start) >= PREFIX_WORDS else None


def select_rows(sources, group_by):
    by_prefix = {}
    positions = []
    for shard, src in enumerate(sources):
        index = 0
        for batch in pq.ParquetFile(src).iter_batches(columns=['text', 'url'], batch_size=BATCH_ROWS):
            for text, url in zip(batch.column(0).to_pylist(), batch.column(1).to_pylist()):
                position = (shard, index)
                if (key := grouping_key(text, url, group_by)) is not None:
                    by_prefix.setdefault(key, []).append(position)
                positions.append(position)
                index += 1
    rng = np.random.default_rng(SEED)
    groups = [rows for rows in by_prefix.values() if len(rows) >= 2]
    focused = set()
    for group in rng.permutation(len(groups)):
        rows = groups[group]
        for chosen in rng.choice(len(rows), size=min(len(rows), 6, FOCUS_ROWS - len(focused)), replace=False):
            focused.add(rows[chosen])
        if len(focused) >= FOCUS_ROWS:
            break
    selected = set(focused)
    for index in rng.permutation(len(positions)):
        if len(selected) >= TOTAL_ROWS:
            break
        selected.add(positions[index])
    if len(selected) != TOTAL_ROWS:
        raise ValueError(f'Only {len(selected)} rows available, expected {TOTAL_ROWS}')
    return sorted(selected), len(focused), len(groups)


def build_sample(sources, output, group_by):
    destination = output / 'input'
    destination.mkdir(parents=True, exist_ok=True)
    marker = destination / 'selection.json'
    if marker.exists():
        info = read_json(marker)
        if info.get('group_by', 'prefix') != group_by or info['source_files'] != [str(p) for p in sources]:
            raise RuntimeError('The existing sample has a different selection configuration')
        return [destination / path for path in info['target_files']], info
    selected, focused_count, num_groups = select_rows(sources, group_by)
    targets = []
    for shard, source in enumerate(sources):
        rows = np.array([idx for file, idx in selected if file == shard], dtype='i8')
        if not len(rows):
            continue
        target = destination / source.name
        src = pq.ParquetFile(source)
        with writer(target, src.schema_arrow) as out:
            begin = 0
            for batch in src.iter_batches(batch_size=BATCH_ROWS):
                end = begin + len(batch)
                indices = rows[np.searchsorted(rows, begin):np.searchsorted(rows, end)] - begin
                if len(indices):
                    out.write_batch(batch.take(pa.array(indices)))
                begin = end
                if end > rows[-1]:
                    break
        targets.append(target)
    info = {'seed': SEED, 'group_by': group_by,
            'method': 'groups of identical normalized initial words or URL host/path plus uniform fill',
            'focused_rows': focused_count, 'sample_rows': TOTAL_ROWS, 'prefix_groups_in_pool': num_groups,
            'source_files': [str(p) for p in sources], 'positions_in_pool': selected,
            'target_files': [p.name for p in targets]}
    write_json(marker, info)
    return targets, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pool', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--group-by', choices=('prefix', 'url'), default='prefix')
    args = parser.parse_args()
    sources = sorted(args.pool.resolve().glob('*.parquet'))
    if not sources:
        parser.error('No Parquet files in sample pool')
    output = args.output.resolve()
    with acquire_lock(output / 'input'):
        targets, _ = build_sample(sources, output, args.group_by)
    execute(targets, output, 4, read_json(output / 'input/selection.json'))
    compare_sample(targets, output)


if __name__ == '__main__':
    main()
