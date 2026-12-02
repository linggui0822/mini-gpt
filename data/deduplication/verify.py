import argparse
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import BATCH_ROWS, INPUT, OUTPUT, THRESHOLDS
from .io_utils import log, read_json, write_json
from .pipeline import inspect


def check_duplicate_export(path, ordinals, reps, relative_offsets, shard_names, raw_flags=None, similarities=None):
    expected_removed = np.flatnonzero(reps >= 0)
    cursor = 0
    columns = ['_dedup_ordinal', '_dedup_source_file', '_dedup_representative_ordinal',
               '_dedup_representative_file', '_dedup_type']
    if similarities is not None:
        columns.append('_dedup_jaccard')
    for batch in pq.ParquetFile(path).iter_batches(batch_size=BATCH_ROWS, columns=columns):
        rows = expected_removed[cursor:cursor + len(batch)]
        source_ords, rep_ords = ordinals[rows], ordinals[reps[rows]]
        if not np.array_equal(batch.column(0).to_numpy(), source_ords) or not np.array_equal(batch.column(2).to_numpy(), rep_ords):
            raise RuntimeError(f'{path}: duplicate ordinals differ from the decision index')
        for col, doc in [(1, source_ords), (3, rep_ords)]:
            expected_sources = shard_names[np.searchsorted(relative_offsets[1:], doc, side='right')]
            if not np.array_equal(batch.column(col).to_numpy(zero_copy_only=False), expected_sources):
                raise RuntimeError(f'{path}: duplicate provenance differs from the input manifest')
        labels = batch.column(4).to_numpy(zero_copy_only=False)
        expected_labels = np.where(raw_flags[rows], 'raw_exact', 'normalized_only') if raw_flags is not None else 'near'
        if not np.all(labels == expected_labels):
            raise RuntimeError(f'{path}: inconsistent duplicate categories')
        if similarities is not None and not np.array_equal(batch.column(5).to_numpy(), similarities[rows]):
            raise RuntimeError(f'{path}: duplicate scores differ from the representative decision index')
        cursor += len(batch)
    if cursor != len(expected_removed):
        raise RuntimeError(f'{path}: not all duplicate decisions were exported')


def read_row(file, ordinal):
    offset = 0
    for group in range(file.num_row_groups):
        size = file.metadata.row_group(group).num_rows
        if ordinal < offset + size:
            return file.read_row_group(group).slice(int(ordinal - offset), 1)
        offset += size
    raise IndexError(ordinal)


def check_unchanged_examples(path, count, raw_ordinals, offsets, source_files):
    parquet = pq.ParquetFile(path)
    positions = [0, count // 2, count - 1]
    for position, original in zip(positions, raw_ordinals):
        shard = np.searchsorted(offsets[1:], original, side='right')
        if not read_row(parquet, position).equals(read_row(source_files[shard], original - offsets[shard])):
            raise RuntimeError(f'{path}: retained text or metadata changed at row {position}')


def verify(root, source):
    paths, manifest = inspect(source)
    if read_json(root / 'reports/input.json') != manifest:
        raise RuntimeError('The original input manifest differs from the manifest recorded at launch')
    summary = read_json(root / 'reports/summary.json')
    if not summary['complete']:
        raise RuntimeError('The pipeline is not yet complete')
    near, exact = summary['near'], summary['exact']
    schema = pq.ParquetFile(paths[0]).schema_arrow
    expected = {'exact/unique.parquet': exact['unique_rows'],
                'exact/duplicates.parquet': exact['total_duplicates'],
                'near/candidate_pairs.parquet': near['candidate_pairs'],
                'near/scored_pairs.parquet': near['verified_pairs']}
    for key, threshold in near['thresholds'].items():
        for name, field in [('unique', 'unique_rows'), ('duplicates', 'duplicates')]:
            expected[f'near/{key}/{name}.parquet'] = threshold[field]
    output = {}
    for name, count in expected.items():
        path = root / name
        f = pq.ParquetFile(path)
        actual = f.metadata.num_rows
        if actual != count:
            raise RuntimeError(f'{name}: {actual:,} rows, expected {count:,}')
        if name.endswith('/unique.parquet') and not f.schema_arrow.equals(schema, check_metadata=True):
            raise RuntimeError(f'{name}: changed output schema')
        output[name] = {'bytes': path.stat().st_size, 'rows': actual}
    exact_index = root / 'intermediate/exact'
    exact_reps = np.load(exact_index / 'representative.npy', mmap_mode='r')
    exact_ords = np.arange(len(exact_reps), dtype='i8')
    exact_raw = np.load(exact_index / 'raw_duplicate.npy', mmap_mode='r')
    offsets = np.r_[0, np.cumsum([item['rows'] for item in manifest['shards']])]
    names = np.array([p.name for p in paths])
    check_duplicate_export(root / 'exact/duplicates.parquet', exact_ords, exact_reps, offsets, names, raw_flags=exact_raw)
    retained_ords = exact_ords[exact_reps < 0]
    del exact_ords
    source_files = [pq.ParquetFile(path) for path in paths]
    exact_count = len(retained_ords)
    examples = [0, exact_count // 2, exact_count - 1]
    check_unchanged_examples(root / 'exact/unique.parquet', exact_count, retained_ords[examples], offsets, source_files)
    representatives = np.load(root / 'intermediate/near/representatives.npy', mmap_mode='r')
    similar = np.load(root / 'intermediate/near/similarities.npy', mmap_mode='r')
    for index, threshold in enumerate(THRESHOLDS):
        row = representatives[index]
        removed = np.flatnonzero(row >= 0)
        kept = row[removed]
        if np.any(kept >= removed) or np.any(row[kept] >= 0):
            raise RuntimeError(f't{threshold}: representative not earlier or not retained')
        if np.any(similar[index, removed] < threshold / 100):
            raise RuntimeError(f't{threshold}: representative score below threshold')
        if len(removed) != near['thresholds'][f't{threshold:03d}']['duplicates']:
            raise RuntimeError(f't{threshold}: incorrect representative counts')
        check_duplicate_export(root / f'near/t{threshold:03d}/duplicates.parquet', retained_ords, row,
                               offsets, names, similarities=similar[index])
        near_count = exact_count - len(removed)
        kept_positions = np.flatnonzero(row < 0)
        examples = kept_positions[[0, near_count // 2, near_count - 1]]
        check_unchanged_examples(root / f'near/t{threshold:03d}/unique.parquet', near_count,
                                 retained_ords[examples], offsets, source_files)
    scores = pq.ParquetFile(root / 'near/scored_pairs.parquet').iter_batches(batch_size=BATCH_ROWS)
    candidates = pq.ParquetFile(root / 'near/candidate_pairs.parquet').iter_batches(batch_size=BATCH_ROWS)
    previous = (-1, -1)
    for score, candidate in zip(scores, candidates, strict=True):
        if not score.select(candidate.schema.names).equals(candidate):
            raise RuntimeError('Candidate and scored pairs differ')
        left, right, common, union, values = [column.to_numpy() for column in score.columns]
        first = (right[0], left[0])
        disorder = (right[1:] < right[:-1]) | ((right[1:] == right[:-1]) & (left[1:] <= left[:-1]))
        if first <= previous or disorder.any() or (left >= right).any():
            raise RuntimeError('Candidate pairs not strictly ordered and unique')
        if (union == 0).any() or (common > union).any() or (values != common / union).any():
            raise RuntimeError('Invalid verified Jaccard value')
        previous = (right[-1], left[-1])
    report = {'complete': True, 'input_files_rechecked': len(paths), 'input_rows': exact['input_rows'],
              'artifacts': output, 'duplicate_exports_match_decisions': True,
              'retained_text_and_metadata_spot_checks': 12, 'all_candidate_rows_compared_with_scored_rows': near['candidate_pairs'],
              'output_disk_free_bytes': shutil.disk_usage(root).free,
              'checkpoint_disk_free_bytes': shutil.disk_usage(root / 'intermediate/near').free}
    write_json(root / 'reports/verification.json', report)
    log(f'Verified {len(output)} Parquet artifacts; {near["candidate_pairs"]:,} candidate and score pairs match')
    return report


def main():
    parser = argparse.ArgumentParser(description='Verify full FineWeb deduplication artifacts')
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    args = parser.parse_args()
    verify(args.output, args.input)


if __name__ == '__main__':
    main()
