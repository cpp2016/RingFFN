"""Regenerate the result tables and figures used by the technical report.

Reads the training logs copied into ``results/logs/<run>/log.json`` and the
fixed-slice validation values recorded in the lab notebook, then writes
``results/summary.csv`` and ``docs/figures/*.png``.

Usage:
    python analysis/build_report_assets.py
"""

import csv
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
LOGS = os.path.join(ROOT, "results", "logs")
FIG = os.path.join(ROOT, "docs", "figures")

# Fixed-slice (262,144 tokens) validation loss.  For runs trained before the
# validation-slice fix (A, R4) these values were recomputed from the final
# checkpoint and are recorded in the lab notebook (sections 14 and 20).
ARMS = [
    dict(
        key="A_s1",
        label="A\nnarrow dense",
        family="dense",
        params=84_757_248,
        ffn_per_layer=2_654_208,
        val=4.0369,
        run="02_pilot_A_s1",
        note="FFN budget 2.65M/layer; primary dense baseline",
    ),
    dict(
        key="R4S",
        label="R4S\nring FFN",
        family="ring",
        params=84_757_248,
        ffn_per_layer=2_654_208,
        val=4.1709,
        run="pilot_R4S_s0",
        note="dense attention + sliding ring FFN (h=6144, N_up=192, N_down=384)",
    ),
    dict(
        key="D0",
        label="D0\ndense 12d$^2$",
        family="dense",
        params=109_530_000,
        ffn_per_layer=4_718_592,
        val=3.9507,
        run=None,
        hours=9.5,
        tok_s=13_700,
        note="dense control at the 12d^2/layer budget",
    ),
    dict(
        key="S4",
        label="S4\nself-similar",
        family="ring",
        params=111_910_000,
        ffn_per_layer=4_718_592,
        val=4.1008,
        run="pilot_S4_s0",
        note="a=1/4: d1=1536, h1=4096, all windows 1/4",
    ),
    dict(
        key="S4H12",
        label="S4H12\nequal heads",
        family="ring",
        params=111_910_000,
        ffn_per_layer=4_718_592,
        val=4.0590,
        run="pilot_S4H12_s0",
        note="S4 with 12 heads x 128 instead of 24 x 64",
    ),
    dict(
        key="R4",
        label="R4 (legacy)\nblock-shared",
        family="invalid",
        params=84_757_248,
        ffn_per_layer=2_654_208,
        val=4.1724,
        run="01_pilot_R4_s0",
        note="block-shared semantics; invalidated, kept as provenance",
    ),
]


def read_run(run):
    if not run:
        return {}
    path = os.path.join(LOGS, run, "log.json")
    if not os.path.exists(path):
        return {}
    log = json.load(open(path))
    train = [e for e in log if "loss" in e]
    val = [(e["step"], e["val_loss"]) for e in log if "val_loss" in e]
    tok_s = sorted(e["tok_s"] for e in train if e.get("tok_s"))
    mem = [e["mem_gb"] for e in train if e.get("mem_gb")]
    hours = train[-1]["elapsed_min"] / 60 if train and train[-1].get("elapsed_min") else None
    return dict(
        tok_s=tok_s[len(tok_s) // 2] if tok_s else None,
        peak_mem_gb=max(mem) if mem else None,
        hours=hours,
        curve=val,
    )


def main():
    os.makedirs(FIG, exist_ok=True)
    rows = []
    for arm in ARMS:
        r = read_run(arm["run"])
        hours = r.get("hours") or arm.get("hours")
        tok_s = r.get("tok_s") or arm.get("tok_s")
        rows.append(
            dict(
                arm=arm["key"],
                description=arm["note"],
                family=arm["family"],
                params=arm["params"],
                ffn_params_per_layer=arm["ffn_per_layer"],
                val_loss_fixed=arm["val"],
                val_ppl=round(float(np.exp(arm["val"])), 2),
                train_tokens=500_170_752,
                wall_clock_hours=round(hours, 2) if hours else None,
                tokens_per_second=round(tok_s) if tok_s else None,
                peak_mem_gb=round(r["peak_mem_gb"], 2) if r.get("peak_mem_gb") else None,
                run=arm["run"],
            )
        )

    with open(os.path.join(ROOT, "results", "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # ---------------------------------------------------------------- figure 1
    plot_rows = [r for r in rows if r["arm"] != "R4"]
    colors = {"dense": "#2f6f9f", "ring": "#c0504d", "invalid": "#999999"}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))

    order = sorted(plot_rows, key=lambda r: r["val_loss_fixed"], reverse=True)
    y = np.arange(len(order))
    ax1.barh(y, [r["val_loss_fixed"] for r in order],
             color=[colors[r["family"]] for r in order], height=0.62)
    ax1.set_yticks(y)
    ax1.set_yticklabels([f'{r["arm"]}' for r in order])
    ax1.set_xlim(3.85, 4.28)
    ax1.set_xlabel("Validation cross-entropy (nats/token), fixed 262k slice")
    for yi, r in zip(y, order):
        ax1.text(r["val_loss_fixed"] + 0.006, yi,
                 f'{r["val_loss_fixed"]:.3f}  ({r["params"] / 1e6:.1f}M)',
                 va="center", fontsize=9)
    ax1.set_title("Lower is better; same 0.5B-token budget", fontsize=10)
    ax1.grid(axis="x", alpha=0.25)

    for r in plot_rows:
        ax2.scatter(r["wall_clock_hours"], r["val_loss_fixed"], s=90,
                    color=colors[r["family"]], zorder=3)
        ax2.annotate(r["arm"], (r["wall_clock_hours"], r["val_loss_fixed"]),
                     textcoords="offset points", xytext=(7, 4), fontsize=9)
    ax2.set_xlabel("Wall-clock hours to 0.5B tokens (M4 Max, 64 GB)")
    ax2.set_ylabel("Validation cross-entropy (nats/token)")
    ax2.set_title("Quality vs. training cost: dense dominates the frontier", fontsize=10)
    ax2.grid(alpha=0.25)
    ax2.set_xlim(5, 31)

    handles = [plt.Rectangle((0, 0), 1, 1, color=colors["dense"]),
               plt.Rectangle((0, 0), 1, 1, color=colors["ring"])]
    ax2.legend(handles, ["dense", "ring / local"], frameon=False, loc="lower right")

    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig1_quality_cost.png"), dpi=200)
    plt.close(fig)

    # ---------------------------------------------------------------- figure 2
    # Only the ring arms share one validation slice (262k).  The dense arms were
    # logged on a 131k slice; showing their curves next to the ring curves would
    # overstate the ring arms, so only their recomputed fixed-slice finals appear
    # as reference lines.
    fig, ax = plt.subplots(figsize=(7.4, 4.3))
    for arm, color, ls in [
        ("R4S", colors["ring"], "-"),
        ("S4", "#8c5a3c", "-"),
        ("S4H12", "#d98b3a", "-"),
    ]:
        curve = (read_run(next(a["run"] for a in ARMS if a["key"] == arm)).get("curve") or [])
        if not curve:
            continue
        steps = [s * 524_288 / 1e9 for s, _ in curve]
        losses = [v for _, v in curve]
        ax.plot(steps, losses, ls, color=color, label=arm, linewidth=1.7)
    ax.axhline(4.0369, color="#2f6f9f", linestyle=":", linewidth=1.6,
               label="A final (4.037, fixed slice)")
    ax.axhline(3.9507, color="#1b3f5c", linestyle=":", linewidth=1.6,
               label="D0 final (3.951, fixed slice)")
    ax.set_xlabel("Training tokens (billions)")
    ax.set_ylabel("Validation cross-entropy (262k slice)")
    ax.set_title("Ring arms never cross the dense references", fontsize=10)
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=3, loc="upper right", fontsize=8.5)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "fig2_curves.png"), dpi=200)
    plt.close(fig)

    print("wrote results/summary.csv and docs/figures/*.png")
    for r in rows:
        print(r["arm"], r["val_loss_fixed"], r["wall_clock_hours"], r["tokens_per_second"])


if __name__ == "__main__":
    main()
