import argparse
import datetime as dt
import os
import shutil
import socket
import time
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import exact_dedup, near_dedup
from .config import BATCH_ROWS, INPUT, OUTPUT, ROWS, SEED, SHARDS
from .io_utils import acquire_lock, log, read_json, resources, write_json, writer


def inspect(directory):
    paths = sorted(directory.glob('*.parquet'))
    expected = [f'{index:03d}_00000.parquet' for index in range(SHARDS)]
    if [path.name for path in paths] != expected:
        raise RuntimeError(f'Incomplete or unexpected FineWeb shard list under {directory}: {paths}')
    files = [pq.ParquetFile(path) for path in paths]
    schema = files[0].schema_arrow
    sizes = [f.metadata.num_rows for f in files]
    if sum(sizes) != ROWS or any(size <= 0 for size in sizes):
        raise RuntimeError(f'FineWeb row count {sum(sizes):,} != {ROWS:,}: {sizes}')
    if any(not f.schema_arrow.equals(schema, check_metadata=True) for f in files):
        raise RuntimeError('Inconsistent FineWeb shard schemas')
    if schema.field('text').type != pa.string() or schema.field('id').type != pa.string():
        raise RuntimeError(f'Unexpected FineWeb schema: {schema}')
    return paths, {'host': socket.gethostname(), 'input_directory': str(directory.resolve()),
                   'shards': [{'path': str(path.resolve()), 'rows': size, 'bytes': path.stat().st_size,
                               'mtime_ns': path.stat().st_mtime_ns} for path, size in zip(paths, sizes)],
                   'rows': sum(sizes), 'bytes': sum(p.stat().st_size for p in paths),
                   'schema': str(schema)}


def sample(paths, count, destination, schema):
    """Sample real rows in source order. Small samples are uniform over the 15 shards."""
    destination.mkdir(parents=True, exist_ok=True)
    targets = [destination / path.name for path in paths]
    if (destination / 'sample.json').exists():
        return targets
    rng = np.random.default_rng(SEED)
    logs = []
    for index, (source, dest) in enumerate(zip(paths, targets)):
        limit = count // len(paths) + (index < count % len(paths))
        f = pq.ParquetFile(source)
        bounds = np.r_[0, np.cumsum([f.metadata.row_group(g).num_rows for g in range(f.num_row_groups)])]
        if count <= 1000:
            rows = np.sort(rng.choice(int(bounds[-1]), size=limit, replace=False))
        else:
            # Contiguous rows form a realistic local stress test for template-heavy groups.
            begin = int(rng.integers(0, int(bounds[-1]) - limit + 1))
            rows = np.arange(begin, begin + limit)
        groups = np.searchsorted(bounds[1:], rows, side='right')
        with writer(dest, schema) as out:
            for group in np.unique(groups):
                # Stream only selected row groups, then select rows within each batch.
                local = rows[groups == group] - bounds[group]
                begin = 0
                for batch in f.iter_batches(row_groups=[int(group)], batch_size=BATCH_ROWS):
                    end = begin + len(batch)
                    selection = local[np.searchsorted(local, begin):np.searchsorted(local, end)] - begin
                    if len(selection):
                        out.write_batch(batch.take(pa.array(selection)))
                    begin = end
                    if end > local[-1]:
                        break
        log(f'sample {count:,}: {index + 1}/{len(paths)} shards')
        logs.append({'source': str(source), 'rows': len(rows), 'first_source_row': int(rows[0]), 'last_source_row': int(rows[-1])})
    write_json(destination / 'sample.json', {'rows': count, 'seed': SEED, 'shards': logs})
    return targets


def execute(paths, root, workers, manifest):
    start = time.monotonic()
    pa.set_cpu_count(min(2, workers))
    pa.set_io_thread_count(min(2, workers))
    with acquire_lock(root):
        reports = root / 'reports'
        reports.mkdir(exist_ok=True)
        manifest_path = reports / 'input.json'
        if manifest_path.exists() and manifest != read_json(manifest_path):
            raise RuntimeError(f'Input manifest changed for {root}; use a new output directory')
        write_json(manifest_path, manifest)
        start_free = shutil.disk_usage(root).free
        files = [pq.ParquetFile(path) for path in paths]
        offsets = np.r_[0, np.cumsum([file.metadata.num_rows for file in files])]
        schema = files[0].schema_arrow
        names = [path.name for path in paths]
        state_path = reports / 'status.json'
        summary_path = reports / 'summary.json'
        if summary_path.exists():
            return read_json(summary_path)
        stage = 'exact'
        started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        try:
            write_json(state_path, {'stage': stage, 'complete': False, 'started_at': started_at, 'pid': os.getpid()})
            exact_dirs, exact_report = exact_dedup.run(paths, offsets, names, schema, root, workers)
            stage = 'near'
            write_json(state_path, {'stage': stage, 'complete': False, 'started_at': started_at, 'pid': os.getpid()})
            near_report = near_dedup.run(paths, offsets, names, schema, exact_dirs, exact_report, root, workers)
            summary = {'complete': True, 'started_at': started_at, 'finished_at': dt.datetime.now(dt.timezone.utc).isoformat(),
                       'host': socket.gethostname(), 'workers': workers, 'input_files': len(paths),
                       'input_rows': int(offsets[-1]), 'cpu_logical_cores': os.cpu_count(),
                       'start_free_disk_bytes': start_free, 'end_free_disk_bytes': shutil.disk_usage(root).free,
                       'output_tree_logical_bytes': sum(p.stat().st_size for p in root.rglob('*') if p.is_file()),
                       'exact': exact_report, 'near': near_report, 'resources_this_invocation': resources(start)}
            write_json(summary_path, summary)
            write_json(state_path, {'stage': 'complete', 'complete': True, 'started_at': started_at})
            log(f'complete: {summary_path}')
            return summary
        except Exception as exc:
            write_json(state_path, {'stage': stage, 'complete': False, 'started_at': started_at,
                                    'error': str(exc), 'resources_this_invocation': resources(start)})
            raise


def main():
    parser = argparse.ArgumentParser(description='Run the FineWeb SHA-256 and MinHash/LSH/Jaccard pipeline')
    parser.add_argument('--input', type=Path, default=INPUT)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6, choices=range(1, 13))
    parser.add_argument('--sample', type=int, choices=(1000, 25000, 100000))
    parser.add_argument('--inspect', action='store_true')
    args = parser.parse_args()
    paths, manifest = inspect(args.input)
    root = args.output.resolve()
    if root == args.input.resolve() or args.input.resolve() in root.parents:
        parser.error('Output must be outside the original shard directory')
    log(f'{manifest["host"]}: {len(paths)} shards, {manifest["rows"]:,} rows, {manifest["bytes"]:,} bytes')
    if args.inspect:
        print(manifest['schema'])
        return
    if args.sample:
        if root == OUTPUT.resolve():
            parser.error('A sample run requires --output pointing to a separate directory')
        with acquire_lock(root / 'input'):
            sample_manifest = root / 'input' / 'source.json'
            if sample_manifest.exists() and read_json(sample_manifest) != manifest:
                raise RuntimeError('Original FineWeb shards changed since sampling')
            write_json(sample_manifest, manifest)
            paths = sample(paths, args.sample, root / 'input', pq.ParquetFile(paths[0]).schema_arrow)
        manifest = {'source': manifest, 'sample': read_json(root / 'input' / 'sample.json')}
    execute(paths, root, args.workers, manifest)
    if args.sample == 1000:
        from .validation import compare_sample

        compare_sample(paths, root)


if __name__ == '__main__':
    main()
