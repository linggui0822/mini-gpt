import tempfile
import unittest
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from data.deduplication import exact_dedup
from data.deduplication.config import BANDS, NUM_PERM
from data.deduplication.minhash_lsh import build, native, sketch
from data.deduplication.near_dedup import apply_edges
from data.deduplication.pipeline import execute
from data.deduplication.shingling import jaccard, shingles


def words(prefix, count):
    return ' '.join(f'{prefix}{i}' for i in range(count))


class DeduplicationTests(unittest.TestCase):
    def test_exact_hashes(self):
        reference = 'Café\ntext'
        norm, raw = exact_dedup.digests(reference)
        self.assertEqual((norm, raw), exact_dedup.digests(reference))
        for variant in ['Café\r\ntext', 'Cafe\u0301\ntext', '  Café\ntext  ']:
            variant_norm, variant_raw = exact_dedup.digests(variant)
            self.assertEqual(variant_norm, norm)
            self.assertNotEqual(variant_raw, raw)
        self.assertNotEqual(norm, exact_dedup.digests('different')[0])

    def test_shingles_and_minhash(self):
        with tempfile.TemporaryDirectory() as d:
            lib = native(build(Path(d)))
            entries = np.empty((10000, 3), 'u4')
            self.assertEqual(shingles('A b C D e f'), {(b'a', b'b', b'c', b'd', b'e'), (b'b', b'c', b'd', b'e', b'f')})
            self.assertEqual(shingles('four words stay here'), set())
            base = words('w', 500)
            texts = [base, base, base.replace('w250 ', 'substitute '),
                     f"{words('w', 240)} {words('other', 260)}", f"{words('w', 25)} {words('far', 475)}", words('alien', 500)]
            sigs, bands = [], []
            for text in texts:
                sig = np.empty(NUM_PERM, 'u4')
                band = np.empty(BANDS, 'u8')
                _, entries, count = sketch(lib, text, entries, sig, band)
                self.assertEqual(count, len(shingles(text)))
                sigs.append(sig)
                bands.append(band)
            self.assertEqual(jaccard(shingles(base), shingles(texts[2])), 491/501)
            self.assertEqual(jaccard(shingles(base), shingles(texts[-1])), 0)
            np.testing.assert_array_equal(sigs[0], sigs[1])
            self.assertTrue((bands[0] == bands[2]).any())
            for text, sig in zip(texts, sigs):
                self.assertAlmostEqual(float((sigs[0] == sig).mean()), jaccard(shingles(base), shingles(text)), delta=0.14)

    def test_thresholds_and_nontransitive_selection(self):
        reps = np.full((3, 4), -1, dtype='i4')
        similarity = np.zeros_like(reps, dtype='f8')
        pairs = np.array([(1 << 32) | 0, (2 << 32) | 1, (3 << 32) | 0], 'u8')
        apply_edges(pairs, np.array([87, 93, 80], 'u4'), np.array([100, 100, 100], 'u4'), reps, similarity)
        self.assertEqual(reps.tolist(), [[-1, 0, -1, 0], [-1, 0, -1, -1], [-1, -1, 1, -1]])

    def test_two_shard_pipeline(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            base = words('w', 200)
            texts = [('Café\ntext', 'Café\ntext', base),
                     ('Cafe\u0301\r\ntext', base.replace('w150 ', 'substitute '), 'four words stay here')]
            paths = []
            for i, group in enumerate(texts):
                path = root / f'shard{i}.parquet'
                ids = [f'd{i}-{j}' for j in range(len(group))]
                pq.write_table(pa.table({'text': group, 'id': ids, 'url': ids}), path)
                paths.append(path)
            report = execute(paths, root / 'out', 2, {'fixture': True})
            out = root / 'out'
            self.assertEqual(report['exact']['raw_exact_duplicates'], 1)
            self.assertEqual(report['exact']['normalized_only_duplicates'], 1)
            self.assertEqual(report['exact']['unique_rows'], 4)
            rows = pq.read_table(out / 'exact/duplicates.parquet').to_pylist()
            self.assertEqual([r['_dedup_representative_id'] for r in rows], ['d0-0'] * 2)
            scores = pq.read_table(out / 'near/scored_pairs.parquet').to_pylist()
            self.assertEqual(len(scores), 1)
            self.assertEqual(scores[0]['jaccard'], jaccard(shingles(texts[0][2]), shingles(texts[1][1])))
            for label in ('t080', 't085', 't090'):
                self.assertEqual(report['near']['thresholds'][label]['duplicates'], 1)
                rows = pq.read_table(out / f'near/{label}/unique.parquet').to_pylist()
                self.assertEqual([r['text'] for r in rows], [texts[0][0], base, texts[1][2]])
            self.assertEqual(execute(paths, out, 2, {'fixture': True}), report)


if __name__ == '__main__':
    unittest.main()
