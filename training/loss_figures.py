"""Loss plots for report publication and a read-only observer of an older training process."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

WIDTH = 5000
PHASES = (0, 10, 25, 50, 75, 100)


def interval(step):
    start = step // WIDTH * WIDTH
    return start, start + WIDTH - 1


def suffix(step):
    start, end = interval(step)
    return f"{start:05}_{end:05}"


def scale(rows):
    if not rows:
        return 0, 1
    values = [r["loss"] for r in rows]
    pad = max(.03, (max(values)-min(values))*.045)
    return math.floor((min(values)-pad)*10)/10, math.ceil((max(values)+pad)*10)/10


def draw(path, kind, rows, start, stop, bounds, total):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp") as tmp:
        xmax = max(start+1,stop)
        low, high = bounds
        cmd = ["set term pngcairo size 1000,500 font 'Sans,11'", f"set output '{tmp.name}'",
               f"set xrange [{start}:{xmax}]", f"set yrange [{low}:{high}]",
               "set xlabel 'Optimizer step'", f"set ylabel '{kind.capitalize()} loss (nats)'",
               "set grid ytics lc rgb '#dddddd'", "set border 3", "set tics nomirror", "unset key"]
        ticks = []
        for phase in PHASES:
            x = round(total*phase/100)
            if start <= x <= stop:
                ticks.append(f"'{phase}%%' {x}")
                cmd.append(f"set arrow from {x}, graph 0 to {x}, graph 1 nohead dt 3 lc rgb '#aaaaaa' back")
        if ticks:
            cmd.extend([f"set x2range [{start}:{xmax}]", "set x2tics ("+",".join(ticks)+")"])
        if rows:
            style = "linespoints pt 7 ps .65" if kind=="validation" or len(rows)==1 else "lines"
            cmd.append(f"plot '-' using 1:2 with {style} lw 1.35 lc rgb '#19568a'")
            cmd.extend(f"{r['step']} {r['loss']}" for r in rows)
            cmd.append("e")
        else:
            cmd.extend(["set label 'No validation measured in this interval yet' at graph .2,.5", "plot 1/0"])
        subprocess.run(["gnuplot"],input="\n".join(cmd)+"\n",text=True,check=True,capture_output=True)
        # Link the finished image under a temporary name; rename publishes it atomically.
        pending = Path(tmp.name+".ready")
        os.link(tmp.name,pending)
        os.replace(pending,path)


def plots(dest, history, valid, total):
    latest = history[-1]["step"]
    for kind, rows in (("training",history),("validation",valid)):
        overall = scale(rows)
        later = scale([r for r in rows if r["step"] >= WIDTH])
        draw(dest/f"{kind}_loss.png",kind,rows,0,latest,overall,total)
        for start in range(0,latest+1,WIDTH):
            stop = min(latest,start+WIDTH-1)
            part = [r for r in rows if start<=r["step"]<=stop]
            path = dest/"segments"/f"{kind}_loss_{suffix(start)}.png"
            draw(path,kind,part,start,stop,later if start else overall,total)


def add_links(report,step):
    marker = "\n<!-- loss figures -->"
    body = report.split(marker)[0].rstrip()
    segment = suffix(step)
    return (body+marker+f"\n\n## 损失曲线（截至第 {step:,} 步）\n\n"
            "[全程训练损失](figures/training_loss.png) · [全程验证损失](figures/validation_loss.png)"
            f" · [历史分段](figures/segments/)\n\n"
            f"![当前区间训练损失](figures/segments/training_loss_{segment}.png)\n\n"
            f"![当前区间验证损失](figures/segments/validation_loss_{segment}.png)\n")


def read_rows(path):
    # Ignore a trailing incomplete append; the next refresh reads it in full.
    with path.open("rb") as f:
        return [json.loads(line) for line in f if line.endswith(b"\n")]


def redraw(run, dest, original):
    finished = (run/"report.json").exists()
    history = read_rows(run/"logs/training.jsonl")
    valid = [v for v in read_rows(run/"logs/validation.jsonl") if v["step"]<=history[-1]["step"]]
    total = json.loads((run/"config.json").read_text())["steps"]
    plots(dest/"figures",history,valid,total)
    text = add_links((original/"training_report.md").read_text(),history[-1]["step"])
    tmp = dest/".training_report.pending"
    tmp.write_text(text)
    tmp.replace(dest/"training_report.md")
    return finished


if __name__=="__main__":
    import shutil
    p=argparse.ArgumentParser()
    p.add_argument("run",type=Path)
    p.add_argument("--dest",type=Path)
    p.add_argument("--original",type=Path)
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    dest=args.dest or args.run
    while True:
        finished=redraw(args.run,dest,args.original or args.run)
        if not args.watch: break
        # Publish only review products. The monitor reads the coherent observer copy
        # while the trainer can still emit its older report at a validation boundary.
        for src in [*sorted((dest/"figures").rglob("*.png")), dest/"training_report.md"]:
            out=args.run/src.relative_to(dest)
            out.parent.mkdir(parents=True,exist_ok=True)
            pending=out.with_suffix(".observer-tmp")
            shutil.copy2(src,pending)
            pending.replace(out)
        if finished or (args.run/"logs/error.json").exists():
            break
        time.sleep(60)
