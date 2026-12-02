"""Render the four review outputs from measurements. All publications are atomic."""
import json
import re
import statistics
import subprocess
from .config import atomic, now
from .loss_figures import add_links, plots

PHASES=(0,10,25,50,75,100)


def lines(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def plot(dest,history,valid,total):
    for key,rows,col,label in [
            ("perplexity",valid,"perplexity","Validation perplexity (log scale)"),
            ("learning_rate",history,"lr","AdamW learning rate"),
            ("gradient_norm",history[1:],"grad_norm","Gradient L2 norm before clipping"),
            ("throughput",history[1:],"tokens_s","Prediction targets / second")]:
        path=dest/"figures"/(key+".png")
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix(".tmp")
        xmax=max(1,history[-1]["step"])
        cmd=[f"set term pngcairo size 1000,500 font 'Sans,11'",f"set output '{tmp}'",
             f"set xrange [0:{xmax}]", "set xlabel 'Optimizer step'",f"set ylabel '{label}'",
             "set grid ytics lc rgb '#dddddd'","set key off","set border 3","set tics nomirror"]
        ticks=[]
        for pct in PHASES:
            step=round(total*pct/100)
            if step<=xmax:
                ticks.append(f"'{pct}%%' {step}")
                cmd.append(f"set arrow from {step}, graph 0 to {step}, graph 1 nohead dt 3 lc rgb '#bbbbbb' back")
        cmd+=["set x2range [0:"+str(xmax)+"]","set x2tics ("+",".join(ticks)+")"]
        if key=="perplexity": cmd.append("set logscale y")
        if not rows:
            cmd+=["set yrange [0:1]","set label 'Awaiting first update' at graph 0.35,0.5","plot 1/0"]
        else:
            style="linespoints pt 7 ps 0.5" if len(rows)<80 else "lines"
            cmd.append(f"plot '-' using 1:2 with {style} lw 1.5 lc rgb '#19568a'")
            cmd.extend(f"{r['step']} {r[col]}" for r in rows)
            cmd.append("e")
        subprocess.run(["gnuplot"],input="\n".join(cmd)+"\n",text=True,check=True,stderr=subprocess.PIPE)
        tmp.replace(path)


def generation_report(dest,cfg,records):
    text=[f"# {cfg['run_id']} · 固定提示词续写",
          "每次使用当前权重、独立随机种子 42、温度 0.8、top-k 50，最多生成 128 个新 Token。"]
    for i,s in enumerate(records[0]["samples"]):
        text.append("## "+s["prompt"])
        for rec in records:
            raw=rec["samples"][i]["prompt"]+rec["samples"][i]["completion"]
            fence="~"*max(3,1+max(map(len,re.findall(r"~+",raw)),default=0))
            text.append(f"### {rec['milestone']}% · 第 {rec['step']} 步 · {rec['consumed']:,} Token · {rec['generated_at']}\n\n{fence}text\n{raw}\n{fence}")
    text.append("## 阅读观察")
    for rec in records:
        samples=[s["completion"] for s in rec["samples"]]
        pairs=[(a.lower(),b.lower()) for s in samples for a,b in zip(s.split(),s.split()[1:])]
        repeated=sum(a==b for a,b in pairs)
        earth=samples[-1]
        text.append(f"- {rec['milestone']}%：五段续写共出现 {repeated} 次相邻相同词和 {sum(s.count('�') for s in samples)} 个解码替代字符。"
                    +("地球公转续写提及 Sun，仍需结合完整句子判断事实。" if re.search(r'\bsun\b',earth,re.I) else "地球公转续写未明确给出 Sun。"))
    atomic(dest/"generation_comparison.md","\n\n".join(text)+"\n")


def render(run,history,valid,records,dest=None,final=None):
    dest=dest or run
    cfg=json.loads((run/"config.json").read_text())
    dest.mkdir(parents=True,exist_ok=True)
    total=cfg["steps"]
    stages={round(total*p/100):p for p in PHASES}
    events=sorted(set(stages)|{v["step"] for v in valid})
    train=[f"# {cfg['run_id']} · 训练报告",
           "吞吐量为更新阶段的预测目标/秒。剩余时间按实测吞吐估算，仅覆盖余下更新。验证使用完整 Validation。"]
    hp=[f"# {cfg['run_id']} · 超参数",
        f"AdamW，β={cfg['betas']}，ε={cfg['eps']}；矩阵权重衰减 {cfg['weight_decay']}，向量参数免衰减。"
        f"微批量 {cfg['micro_batch']}，累积 {cfg['accumulation']} 次，有效批量 {cfg['effective_batch_size']}。"
        f"精度 {cfg['precision']}，FP32 主参数；梯度 L2 裁剪阈值 {cfg['max_grad_norm']}。"
        f"线性预热 {round(total*cfg['warmup_ratio'])} 步至 {cfg['max_lr']}，随后余弦衰减至 {cfg['min_lr']}。种子 42，上下文 512。",
        "| Step | UTC 时间 | 当前学习率 | 裁剪前梯度范数 | 阶段最大范数 | 超阈值步数 / 本段更新 |\n|---:|---|---:|---:|---:|---:|"]
    prev=0
    for step in events:
        if step>history[-1]["step"]: break
        r=history[step]
        vs=[v for v in valid if v["step"]<=step]
        v=vs[-1]
        block=history[prev+1:step+1]
        change=r["mean50"]-history[prev]["mean50"]
        valtrend=(f"本次验证较上次变化 {v['loss']-vs[-2]['loss']:+.4f}。" if len(vs)>1 and step==v["step"] else "")
        eta=r["eta_seconds"]
        train.append(f"## 第 {step:,}/{total:,} 步 · {r['progress']:.1f}% · {r['consumed']:,} Token\n\n"
                     f"{r['timestamp']}。训练损失 {r['loss']:.4f}，最近最多 50 步均值 {r['mean50']:.4f}。"
                     f"验证损失 {v['loss']:.4f}、困惑度 {v['perplexity']:.2f}（实测于第 {v['step']} 步）。"
                     +(f"近期训练均值较上个记录点变化 {change:+.4f}。{valtrend}" if step else "随机初始化基线。")
                     +f"\n\n当前吞吐 {r['tokens_s']:,.0f}，GPU 利用率 {r['gpu_util']}%，已分配显存峰值 {r['gpu_mib']:.0f} MiB。"
                     +f"已用 {r['elapsed']/60:.1f} 分钟，预计剩余 "+(f"{eta/60:.1f} 分钟。" if eta is not None else "待测。")
                     +r["diagnosis"])
        hp.append(f"| {step} | {r['timestamp']} | {r['lr']:.7g} | {r['grad_norm']:.3f} | "
                  f"{max((z['grad_norm'] for z in block),default=0):.3f} | {sum(z['grad_norm']>cfg['max_grad_norm'] for z in block)} / {len(block)} |")
        prev=step
    if final:
        train.append(f"## 最终总结\n\n完成 1 个 epoch，{total:,} 次更新，总用时 {final['elapsed']/60:.2f} 分钟。"
                     f"初始至最终验证损失 {valid[0]['loss']:.4f} → {valid[-1]['loss']:.4f}；"
                     f"最佳为第 {final['best']['step']:,} 步的 {final['best']['loss']:.4f}。更新阶段平均 {history[-1]['average_tokens_s']:,.0f} Token/s。")
    plots(dest/"figures",history,valid,total)
    atomic(dest/"training_report.md",add_links("\n\n".join(train),history[-1]["step"]))
    atomic(dest/"hyperparameters.md","\n\n".join(hp[:2])+"\n\n"+"\n".join(hp[2:])+"\n")
    if records: generation_report(dest,cfg,records)
    plot(dest,history,valid,total)


def publish(run,status,history,valid,milestone,samples):
    log=run/"logs/generations.jsonl"
    records=[r for r in lines(log) if r["step"]<status["step"]]
    if samples is not None:
        records.append(dict(step=status["step"],milestone=milestone,consumed=status["consumed"],generated_at=now(),samples=samples))
    if samples is not None or len(records)!=len(lines(log)):
        atomic(log,"".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    render(run,history,valid,records)
    print("REVIEW",status["step"],valid[-1]["loss"],flush=True)
