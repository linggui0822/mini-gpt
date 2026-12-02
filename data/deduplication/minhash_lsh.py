import ctypes as ct
import hashlib
import mmap
import os
import shutil
import subprocess
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .config import BANDS, BATCH_ROWS, CANDIDATE_PART_ROWS, NUM_PERM
from .io_utils import guard_disk, log, read_json, write_json
from .shingling import canonical_words

META = np.dtype([('offset', '<u8'), ('count', '<u4'), ('text_size', '<u4'),
                 ('file', '<u4'), ('padding', '<u4')])
PTR = ct.c_void_p


def build(directory):
    source = Path(__file__).with_name('native.cpp')
    stamp = hashlib.sha256(source.read_bytes()).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    target = directory / f'dedup-{stamp}.so'
    if not target.exists():
        temp = target.with_suffix(f'.{os.getpid()}.tmp')
        subprocess.run(['g++', '-std=c++17', '-O3', '-march=native', '-shared', '-fPIC',
                        str(source), '-o', str(temp), '-lstdc++fs'], check=True)
        temp.replace(target)
    return target


@lru_cache(maxsize=2)
def native(path):
    lib = ct.CDLL(str(path))
    lib.sketch.argtypes = [ct.c_char_p, ct.c_uint32, PTR, PTR]
    lib.sketch.restype = ct.c_uint32
    lib.hash_bands.argtypes = [PTR, PTR]
    lib.hash_bands.restype = None
    lib.emit_band.argtypes = [PTR, PTR, ct.c_size_t, PTR, ct.c_uint, ct.c_uint, ct.c_char_p, PTR, PTR]
    lib.emit_band.restype = ct.c_int
    lib.score_pairs.argtypes = [PTR, ct.c_size_t, PTR, PTR, PTR, PTR]
    lib.score_pairs.restype = None
    return lib


def sketch(lib, text, entries, signature, bands):
    words = canonical_words(text)
    capacity = max(1, words.count(b' ') - 3)
    if capacity > len(entries):
        entries = np.empty((capacity, 3), dtype='u4')
    count = lib.sketch(words, len(words), entries.ctypes.data, signature.ctypes.data)
    if count:
        lib.hash_bands(signature.ctypes.data, bands.ctypes.data)
    else:
        bands.fill(0)
    return words, entries, count


def sketch_shard(source, size, number, output, library):
    done = output / 'sketch.json'
    if done.exists():
        return read_json(done)
    output.mkdir(parents=True, exist_ok=True)
    lib = native(library)
    keys = np.lib.format.open_memmap(output / 'bands.npy', mode='w+', dtype='u8', shape=(size, BANDS))
    meta = np.zeros(size, dtype=META)
    entries = np.empty((4096, 3), dtype='u4')
    signature = np.empty(NUM_PERM, dtype='u4')
    position = offset = 0
    with (output / 'shingles.bin').open('wb', buffering=2**20) as data:
        data.write(b'\0')  # Allow mmap even when every document is short.
        offset += 1
        for batch in pq.ParquetFile(source).iter_batches(columns=['text'], batch_size=BATCH_ROWS):
            guard_disk(output)
            for text in batch.column(0).to_pylist():
                words, entries, count = sketch(lib, text, entries, signature, keys[position])
                meta[position] = offset, count, len(words) if count else 0, number, 0
                if count:
                    data.write(words)
                    data.write(memoryview(entries[:count]).cast('B'))
                    offset += len(words) + count * entries.strides[0]
                position += 1
    if position != size:
        raise RuntimeError(f'Shingle count mismatch for {source}: {position} != {size}')
    keys.flush()
    np.save(output / 'meta.npy', meta)
    counts = meta['count']
    valid = counts[counts > 0]
    bins = [0, 1, 5, 16, 64, 256, 1024, 4096, 16384, np.inf]
    summary = {'documents': size, 'signatures': len(valid), 'short_documents': size - len(valid),
               'shingles': int(valid.sum()), 'min': int(valid.min()) if len(valid) else None,
               'max': int(valid.max()) if len(valid) else None, 'shingle_histogram': np.histogram(counts, bins)[0].tolist(),
               'bytes': offset}
    write_json(done, summary)
    log(f'shingles and MinHash shard {number + 1}: {len(valid):,} signatures, {offset / 2**30:.2f} GiB')
    return summary


def prepare(sources, sizes, root, workers):
    library = build(root / 'build')
    dirs = [root / f'shard-{n:02d}' for n in range(len(sources))]
    with ProcessPoolExecutor(max_workers=min(workers, len(sources))) as pool:
        jobs = [pool.submit(sketch_shard, p, size, n, dirs[n], library) for n, (p, size) in enumerate(zip(sources, sizes))]
        summaries = [job.result() for job in jobs]
    count = sum(sizes)
    keys_file, meta_file = root / 'bands.npy', root / 'meta.npy'
    if not (root / 'sketch.json').exists():
        keys = np.lib.format.open_memmap(keys_file, mode='w+', dtype='u8', shape=(count, BANDS))
        meta = np.lib.format.open_memmap(meta_file, mode='w+', dtype=META, shape=(count,))
        begin = 0
        for folder, size in zip(dirs, sizes):
            guard_disk(root)
            keys[begin:begin+size] = np.load(folder / 'bands.npy', mmap_mode='r')
            meta[begin:begin+size] = np.load(folder / 'meta.npy', mmap_mode='r')
            begin += size
        keys.flush()
        meta.flush()
        write_json(root / 'sketch.json', {'rows': count})
    return library, dirs, np.load(keys_file, mmap_mode='r'), np.load(meta_file, mmap_mode='r'), summaries


def enumerate_bands(lib, keys, meta, root):
    eligible = np.flatnonzero(meta['count']).astype('u4')
    partitions = (len(keys) + CANDIDATE_PART_ROWS - 1) // CANDIDATE_PART_ROWS
    folders = [root / f'band-{band:02d}' for band in range(BANDS)]
    summaries = []
    for band, folder in enumerate(folders):
        done = folder / 'summary.json'
        if not done.exists():
            folder.mkdir(parents=True, exist_ok=True)
            for incomplete in folder.glob('part-*.bin'):
                incomplete.unlink()
            guard_disk(folder)
            values = keys[:, band][eligible]
            order = np.argsort(values, kind='stable')
            sorted_values, docs = values[order], eligible[order]
            histogram = np.zeros(64, dtype='u8')
            stats = np.zeros(4, dtype='u8')
            status = lib.emit_band(sorted_values.ctypes.data, docs.ctypes.data, len(docs), keys.ctypes.data,
                                   band, partitions, os.fsencode(folder), histogram.ctypes.data, stats.ctypes.data)
            if status:
                raise RuntimeError(f'LSH band {band} failed: status {status}, 2 means free-disk reserve reached')
            candidates, buckets, largest, collisions = map(int, stats)
            write_json(done, {'band': band, 'candidate_pairs': candidates, 'buckets': buckets,
                              'largest_bucket': largest, 'band_pair_collisions': collisions,
                              'bucket_size_histogram': {str(2**i): int(v) for i, v in enumerate(histogram) if v}})
            log(f'LSH band {band + 1}/{BANDS}: {buckets:,} buckets, {candidates:,} new candidates, largest {largest:,}')
        summaries.append(read_json(done))
    return folders, partitions, summaries


class ShingleReader:
    def __init__(self, stack, lib, folders, meta):
        self.lib = lib
        self.meta = meta
        self.maps = []
        self.addresses = (PTR * len(folders))()
        for number, folder in enumerate(folders):
            with (folder / 'shingles.bin').open('rb') as data:
                mem = stack.enter_context(mmap.mmap(data.fileno(), 0, access=mmap.ACCESS_COPY))
            self.maps.append(mem)
            self.addresses[number] = ct.addressof(ct.c_char.from_buffer(mem))

    def score(self, pairs):
        intersection = np.empty(len(pairs), dtype='u4')
        union = np.empty_like(intersection)
        self.lib.score_pairs(pairs.ctypes.data, len(pairs), self.meta.ctypes.data,
                             self.addresses, intersection.ctypes.data, union.ctypes.data)
        return intersection, union
