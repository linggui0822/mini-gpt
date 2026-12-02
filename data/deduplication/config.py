from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FINEWEB = ROOT / 'data/pretraining/fineweb'
INPUT = FINEWEB / 'raw/sample-10BT/partial'
OUTPUT = FINEWEB / 'dedup'
SHARDS = 15
ROWS = 14_868_862
BATCH_ROWS = 8192
SEED = 42
SHINGLE_WORDS = 5
NUM_PERM = 128
BANDS = 16
ROWS_PER_BAND = 8
THRESHOLDS = (80, 85, 90)
CANDIDATE_PART_ROWS = 65_536
DISK_RESERVE = 30 * 1024**3
