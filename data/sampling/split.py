"""Build, verify, then atomically publish the corpus on the source filesystem."""
from collections import Counter
from contextlib import ExitStack
import json
import sqlite3
from urllib.parse import urlsplit
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
from .config import *
from .sample import select

LENGTH = [0, 64, 256, 512, 1024, 2048, 4096, 8192, 16384, 65536]
SCORE = [0, .5, .65, .75, .8, .85, .9, .95, .99, 1]


def hostname(url):
    try:
        return urlsplit(url).hostname or "(missing)"
    except (ValueError, TypeError):
        return "(invalid)"


class Stats:
    def __init__(self):
        self.docs = self.tokens = 0
        self.hist = {}
        self.crawls = Counter()
        self.domains = Counter()

    def update(self, lengths, tokens, scores, domains, dumps):
        self.docs += len(tokens)
        self.tokens += int(tokens.sum())
        for name, values, edges in [("characters", lengths, LENGTH),
                                    ("tokens", tokens, LENGTH), ("language_score", scores, SCORE)]:
            known = values[~np.isnan(values)]
            counts = np.bincount(np.searchsorted(edges, known, side="right"),
                                 minlength=len(edges)+1)
            counts = np.append(counts, len(values)-len(known))
            self.hist[name] = self.hist.get(name, 0) + counts
        self.domains.update(domains)
        self.crawls.update(dumps)

    def report(self):
        return dict(documents=self.docs, estimated_tokens=self.tokens,
                    histograms={k:v.tolist() for k,v in self.hist.items()},
                    crawl_counts=self.crawls)


def export(labels, stage, db):
    pf = pq.ParquetFile(SOURCE)
    stats = {name:Stats() for name in ["source", *TARGETS]}
    db.execute("create table hosts(part text, host text, n integer, primary key(part,host)) without rowid")
    def flush():
        for name, s in stats.items():
            db.executemany("insert into hosts values(?,?,?) on conflict(part,host) do update set n=n+excluded.n",
                           ((name,k,v) for k,v in s.domains.items()))
            s.domains.clear()
        db.commit()
    with ExitStack() as stack:
        writers = {k:stack.enter_context(pq.ParquetWriter(stage/p, pf.schema_arrow, compression="zstd"))
                   for k,p in PATHS.items()}
        start = 0
        for batch in pf.iter_batches(batch_size=BATCH):
            rows = len(batch)
            codes = labels[start:start+rows]
            if batch.column("text").null_count:
                raise ValueError("Null source text")
            values = [pc.utf8_length(batch.column("text")).to_numpy(),
                      batch.column("token_count").to_numpy(),
                      batch.column("language_score").to_numpy(zero_copy_only=False),
                      np.array([hostname(u) for u in batch.column("url").to_pylist()], dtype=object),
                      np.array(batch.column("dump").to_pylist(), dtype=object)]
            stats["source"].update(*values)
            for i, name in enumerate(TARGETS, 1):
                mask = codes == i if i < 3 else (codes >= 3) & (codes <= i)
                if mask.any():
                    writers[name].write_batch(batch.filter(pa.array(mask)))
                    stats[name].update(*(v[mask] for v in values))
            start += rows
            if start % 262144 == 0:
                flush()
                progress("export and distributions", start)
        flush()
    return {k:v.report() for k,v in stats.items()}


def main():
    from .verify import verify
    start = time.monotonic()
    if OUT.exists():
        raise FileExistsError(OUT)
    WORK.mkdir()
    stage = WORK / "ready"
    (stage/"train").mkdir(parents=True)
    labels, bounds = select()
    progress("rank complete", len(labels))
    with sqlite3.connect(WORK/"stats.sqlite") as db:
        stats = export(labels, stage, db)
        manifest = dict(source=str(SOURCE.relative_to(ROOT)), source_sha256=checksum(SOURCE),
                        source_rows=ROWS, seed=SEED, rank="SHA256(ASCII 42 || NUL || UTF8(id)), ascending",
                        split_order=list(TARGETS), target_tokens=TARGETS, inclusive_upper_keys=bounds,
                        output_order="source physical row order", token_estimator="FineWeb token_count",
                        files={k:dict(path=p, sha256=checksum(stage/p), bytes=(stage/p).stat().st_size)
                               for k,p in PATHS.items()})
        (stage/"manifest.json").write_text(json.dumps(manifest, indent=2))
        verified = verify(stage, manifest, check_hash=False)
        report = dict(statistics=stats, verification=verified,
                      histogram_edges=dict(characters=LENGTH,tokens=LENGTH,language_score=SCORE),
                      histogram_order="underflow, left-inclusive bins, final overflow including last edge, missing",
                      domain_definition="lowercase URL hostname including subdomains",
                      top_hosts={k:db.execute("select host,n from hosts where part=? order by n desc,host limit 10",(k,)).fetchall() for k in stats})
        with (stage/"report.json").open("w") as out:
            out.write(json.dumps(report, indent=2)[:-1] + ',"domain_counts":{')
            for i,k in enumerate(stats):
                if i:
                    out.write(",")
                out.write(json.dumps(k)+":{")
                for j,(host,count) in enumerate(db.execute("select host,n from hosts where part=? order by host",(k,))):
                    if j:
                        out.write(",")
                    out.write(json.dumps(host)+":"+str(count))
                out.write("}")
            out.write('},"wall_seconds":'+str(round(time.monotonic()-start,2))+"}")
    stage.rename(OUT)
    import shutil
    shutil.rmtree(WORK)
    progress("published", OUT)


if __name__ == "__main__":
    main()
