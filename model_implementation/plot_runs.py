"""
plot_runs.py -- training curves from runs/<name>/metrics.jsonl.

    python plot_runs.py runs/cnn_overfit
    python plot_runs.py runs/cnn runs/transformer --out figures
"""
import argparse
import json
from pathlib import Path
import matplotlib.ticker as ticker

import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "figure.figsize": (6.0, 3.8)})


def read_metrics(run):
    rows = {}
    with open(Path(run) / "metrics.jsonl", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                rows[r["epoch"]] = r
    return [rows[e] for e in sorted(rows)]


def series(rows, key, scale=1.0):
    pts = [(r["epoch"], r[key] * scale) for r in rows if r.get(key) is not None]
    return [p[0] for p in pts], [p[1] for p in pts]


def save(fig, out, name):
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out / name}.png/.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+", help="run directories containing metrics.jsonl")
    ap.add_argument("--out", default="./figures")
    a = ap.parse_args()
    out = Path(a.out)
    data = {Path(r).name: read_metrics(r) for r in a.runs}

    # loss: train solid, validation dashed
    fig, ax = plt.subplots()
    for i, (name, rows) in enumerate(data.items()):
        x, y = series(rows, "train_loss")
        ax.plot(x, y, marker="o", markersize=2, color=f"C{i}",linewidth=0.8, label=f"train loss")
        x, y = series(rows, "val_loss")
        if x:
            ax.plot(x, y, marker="o", markersize=2, color="red", linewidth=0.8, label=f"validation loss")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 80])
    ax.set_ylim(0, 2.5)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("CTC loss")
    ax.legend(frameon=True)
    ax.grid(True)
    save(fig, out, "loss")

    # error rates in percent: WER solid, CER dashed
    fig, ax = plt.subplots()
    for i, (name, rows) in enumerate(data.items()):
        x, y = series(rows, "wer", 100)
        if x:
            ax.plot(x, y, marker="o",markersize=2,linewidth=0.8, color=f"C{i}", label="WER")
            
        x, y = series(rows, "cer", 100)
        if x:
            ax.plot(x, y, marker="o", markersize=2, linewidth=0.8, color="red", label="CER")
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 5, 10, 20, 50, 80])
    ax.set_ylim(0, 100)
    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Error rate (%)")
    ax.legend(frameon=True)
    ax.grid(True)
    save(fig, out, "error_rates")

    for name, rows in data.items():
        with_val = [r for r in rows if r.get("val_loss") is not None]
        if with_val:
            best = min(with_val, key=lambda r: r["val_loss"])
            print(f"{name}: best val_loss {best['val_loss']:.3f} at epoch {best['epoch']} "
                  f"(WER {best.get('wer', float('nan')):.2%}, CER {best.get('cer', float('nan')):.2%}); "
                  f"last epoch {rows[-1]['epoch']}")


if __name__ == "__main__":
    main()
