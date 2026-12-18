"""系列別BD-rateと実測訓練診断を描く。"""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiments.route9_joint.common import read_json


def series_plot(run):
    table = read_json(run / "summary.json")
    names = list(table)
    positions = np.arange(len(names))
    modes = ("A", "B", "C", "D")
    labels = (
        "Frozen Route9",
        "Fixed generation",
        "Measured oracle",
        "PG actor + scorer",
    )
    colors = ("#65748b", "#2b7891", "#16a085", "#d57b30")
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    for y, m in zip(axes, ("d1", "d2")):
        for offset, mode, label, color in zip(
            np.arange(4) - 1.5, modes, labels, colors
        ):
            values = []
            for name in names:
                row = table[name][mode]
                if mode == "C":
                    row = row["curves"]
                x = row[m]["akima"]
                values.append(
                    x["bd_rate_percent"]
                    if x["status"] == "ok" and x.get("strict_status") != "invalid"
                    else np.nan
                )
            y.bar(positions + offset * 0.18, values, 0.17, label=label, color=color)
        y.axhline(-5, color="#9d3030", linestyle="--", linewidth=1)
        y.set_ylabel(m.upper() + " Akima BD-rate (%)")
        y.grid(axis="y", alpha=0.18)
    axes[0].legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1))
    axes[1].set_xticks(positions, names, rotation=20)
    fig.savefig(run / "series_bd_rate.png", dpi=170)
    plt.close(fig)


def train_plot(run):
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True, layout="constrained")
    for name, color in (("pg", "#2b7891"), ("pairs", "#d57b30")):
        with (run / f"train_{name}/training.csv").open() as f:
            values = list(csv.DictReader(f))
        x = [int(v["step"]) for v in values]
        for ax, k, label in zip(
            axes,
            ("reward", "actor_norm", "score_loss"),
            ("Actual RD reward", "Actor gradient L2", "Two-axis scorer loss"),
        ):
            y = [float(v[k]) if v[k] != "" else np.nan for v in values]
            ax.plot(x, y, "o-", color=color, label=name, markersize=3)
            ax.set_ylabel(label)
            ax.grid(alpha=0.18)
    axes[0].legend()
    axes[-1].set_xlabel("Update")
    fig.savefig(run / "short_training.png", dpi=170)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    series_plot(a.run)
    train_plot(a.run)


if __name__ == "__main__":
    main()
