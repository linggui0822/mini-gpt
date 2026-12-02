import time
from itertools import combinations

import numpy as np
import pyarrow.parquet as pq

from .config import THRESHOLDS
from .io_utils import log, write_json
from .shingling import shingles


def compare_sample(paths, root):
    start = time.monotonic()
    documents = [text for path in paths for text in pq.read_table(path, columns=['text'])['text'].to_pylist()]
    retained = np.load(root / 'intermediate/exact/representative.npy') < 0
    sets = {index: shingles(documents[index]) for index in np.flatnonzero(retained)}
    sets = {index: values for index, values in sets.items() if values}
    scores = pq.read_table(root / 'near/scored_pairs.parquet').to_pylist()
    scored = {(row['left_ordinal'], row['right_ordinal']): row for row in scores}
    if len(scored) != len(scores):
        raise RuntimeError('Duplicate scored pair in sample output')
    candidates = pq.read_table(root / 'near/candidate_pairs.parquet').to_pylist()
    if [(r['left_ordinal'], r['right_ordinal']) for r in candidates] != list(scored):
        raise RuntimeError('Candidate and scored output pairs differ')
    truth = {t: set() for t in THRESHOLDS}
    for x, y in combinations(sets, 2):
        common = len(sets[x] & sets[y])
        union = len(sets[x]) + len(sets[y]) - common
        if (row := scored.get((x, y))) is not None:
            if row['intersection'] != common or row['union'] != union or row['jaccard'] != common / union:
                raise RuntimeError(f'Jaccard mismatch for sample pair {(x, y)}')
        for t in THRESHOLDS:
            if common * 100 >= t * union:
                truth[t].add((x, y))
    possible = len(sets) * (len(sets) - 1) // 2
    metrics = {}
    for t in THRESHOLDS:
        key = f't{t:03d}'
        predicted = {pair for pair, row in scored.items() if row['intersection'] * 100 >= t * row['union']}
        tp, fp, fn = len(predicted & truth[t]), len(predicted - truth[t]), len(truth[t] - predicted)
        if fp:
            raise RuntimeError(f'False positives in exact verification at {t}: {fp}')
        metrics[key] = {'threshold': t / 100, 'truth_pairs': len(truth[t]), 'predicted_pairs': len(predicted),
                        'true_positives': tp, 'false_positives': fp, 'false_negatives': fn,
                        'precision': tp / (tp + fp) if tp + fp else None,
                        'recall': tp / (tp + fn) if tp + fn else None}
    report = {'sample_rows': len(documents), 'exact_unique': int(retained.sum()), 'eligible_rows': len(sets),
              'direct_pair_comparisons': possible, 'candidate_pairs': len(scored),
              'candidate_reduction': 1 - len(scored) / possible if possible else None,
              'metrics': metrics, 'wall_seconds': round(time.monotonic() - start, 3), 'complete': True}
    write_json(root / 'reports' / 'validation.json', report)
    log(f'validation complete: {possible:,} exhaustive pairs, {len(scored):,} LSH candidates, {metrics}')
    return report
