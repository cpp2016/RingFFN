"""画训练曲线：val loss 与 val ppl 对 tokens（多组叠图）。

用法：.venv/bin/python eval_curves.py runs/*/
输出：runs/curves_val.png（双面板：loss 与 ppl）、runs/val_summary.csv
"""

import glob
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def load(run_dir):
    f = os.path.join(run_dir, "log.json")
    if not os.path.exists(f):
        return None
    log = json.load(open(f))
    pts = [(e.get("val_tokens"), e["val_loss"], np.exp(e["val_loss"])) for e in log if "val_loss" in e]
    pts = [(t if t is not None else 0, l, p) for t, l, p in pts]
    return pts if pts else None

def main():
    run_dirs = sys.argv[1:] or sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runs", "*")))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    rows = []
    for rd in sorted(run_dirs):
        pts = load(rd)
        if not pts:
            continue
        name = os.path.basename(rd.rstrip("/"))
        toks = [p[0] / 1e9 for p in pts]
        losses = [p[1] for p in pts]
        ppls = [p[2] for p in pts]
        ax1.plot(toks, losses, marker="o", ms=3, label=name)
        ax2.plot(toks, ppls, marker="o", ms=3, label=name)
        for t_, l_, pp_ in pts:
            rows.append((name, t_, l_, pp_))
        print(f"{name}: 最终 val loss={losses[-1]:.4f} ppl={ppls[-1]:.2f} @ {toks[-1]:.2f}B tokens")
    ax1.set_xlabel("训练 tokens (B)"); ax1.set_ylabel("val loss (nats/token)"); ax1.set_title("Validation Loss"); ax1.legend(); ax1.grid(alpha=0.3)
    ax2.set_xlabel("训练 tokens (B)"); ax2.set_ylabel("val ppl"); ax2.set_title("Validation Perplexity"); ax2.legend(); ax2.grid(alpha=0.3)
    fig.tight_layout()
    out_png = os.path.join(os.path.dirname(run_dirs[0]) if run_dirs else ".", "curves_val.png")
    fig.savefig(out_png, dpi=150)
    with open(os.path.join(os.path.dirname(out_png), "val_summary.csv"), "w") as f:
        f.write("run,val_tokens,val_loss,val_ppl\n")
        for r in rows:
            f.write(f"{r[0]},{r[1]},{r[2]},{r[3]}\n")
    print("已写出", out_png)

if __name__ == "__main__":
    main()
