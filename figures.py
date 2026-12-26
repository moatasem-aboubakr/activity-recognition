"""Regenerate the paper's empirical figures from the frozen results."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from models import MODELS
from prepare import LABELS, load
from train import SEEDS, OUT

FIG = Path("figures")
COLORS = ("#14589b", "#d55525", "#00836e")
plt.rcParams.update({"font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.axisbelow": True,
                     "axes.edgecolor": "#7c8794", "axes.titleweight": "bold",
                     "grid.color": "#dce2e9", "legend.frameon": False})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=280, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def curves(selection):
    folder = OUT / selection["variant"]
    runs, history = read(folder / "runs.csv"), read(folder / "curves.csv")
    fig, axes = plt.subplots(2, 3, figsize=(8.4, 3.65), sharex=True,
                             sharey="row", layout="constrained")
    for i, name in enumerate(MODELS):
        chosen = selection["models"][name]
        axes[0, i].set_title(name)
        for r in runs:
            if (r["name"] != name or r["length"] != "128" or r["spread"] != "True"
                    or int(r["config"]) != chosen["config"]
                    or r["jitter"] != str(chosen["jitter"])):
                continue
            trace = [h for h in history if h["id"] == r["id"]]
            t = np.arange(1, len(trace) + 1)
            for key, ax, c in zip(("train_loss", "val_loss", "grad"), (0, 0, 1), COLORS):
                values = [float(h[key]) for h in trace]
                axes[ax, i].plot(t, values, color=c, alpha=0.78, lw=1.05)
                if key == "val_loss":
                    k = int(r["best_epoch"]) - 1
                    axes[ax, i].scatter(t[k], values[k], color=c, s=13)
        for ax in axes[:, i]:
            ax.grid(axis="y")
            ax.set_yscale("log")
        axes[1, i].set_xlabel("Epoch")
    axes[0, 0].set_ylabel("Cross-entropy")
    axes[1, 0].set_ylabel("Gradient norm")
    save(fig, "training")


def sensitivity():
    data = read(OUT / "sensitivity.csv")
    fig, ax = plt.subplots(figsize=(4.35, 2))
    for name, c in zip(MODELS, COLORS):
        lines = np.array([float(r["norm"]) for r in data if r["name"] == name])
        ax.plot(lines.reshape(3, 128).mean(0), lw=1, label=name, color=c)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1))
    ax.set(xlabel="Input sample", ylabel="Mean gradient norm", xlim=(0, 127))
    ax.grid(axis="y")
    save(fig, "sensitivity")


def confusion(rows):
    truth = np.array([int(r["truth"]) for r in rows])
    fig, axes = plt.subplots(1, 3, figsize=(8.45, 2.65), layout="constrained")
    for i, name in enumerate(MODELS):
        ax = axes[i]
        cm = np.zeros((6, 6))
        for seed in SEEDS:
            p = [int(r[f"{name}_{seed}"]) for r in rows]
            np.add.at(cm, (truth, p), 1)
        cm *= 100 / cm.sum(1, keepdims=True)
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=100)
        for a, b in np.ndindex(cm.shape):
            ax.text(b, a, f"{cm[a,b]:.1f}", ha="center", va="center",
                    fontsize=8, color="white" if cm[a,b] > 55 else "#0c2340")
        ax.set_xticks(range(6), ["Walk", "Up", "Down", "Sit", "Stand", "Lie"], rotation=40)
        ax.set_yticks(range(6), LABELS if i == 0 else [])
        ax.set_title(name)
    save(fig, "confusion")


def samples(rows, name):
    x, y, _ = load("test")
    key = f"{name}_17"
    pred = np.array([int(r[key]) for r in rows])
    fig, axes = plt.subplots(2, 2, figsize=(5.1, 3), sharex=True, layout="constrained")
    for col, mask in enumerate(((y == pred) & (y == 0), y != pred)):
        k = np.flatnonzero(mask)[0]
        axes[0, col].set_title(f"{LABELS[y[k]]} → {LABELS[pred[k]]}", fontsize=10)
        for a in range(2):
            for j, c in enumerate(COLORS):
                axes[a, col].plot(np.arange(128) / 50, x[k, :, 3*a+j], color=c, lw=0.9)
            axes[a, col].grid(axis="y")
        axes[1, col].set_xlabel("Time (s)")
    axes[0, 0].set_ylabel("Accel. (g)")
    axes[1, 0].set_ylabel("Gyro (rad/s)")
    save(fig, "examples")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    selection = json.loads((OUT / "selection.json").read_text())
    rows = read(OUT / "predictions.csv")
    curves(selection)
    sensitivity()
    confusion(rows)
    samples(rows, selection["deployment"])
