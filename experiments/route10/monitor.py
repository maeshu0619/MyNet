"""Route1の日付・時刻構成に合わせ、checkpointの履歴からCSVと図を復元する。"""

import csv
from datetime import datetime
import json
from pathlib import Path
import re
import tempfile

from experiments.route9.log_paths import JST


DATED_FILES = {
    ".txt": "MyNetwork_train.txt",
    "_training.csv": "training.csv",
    "_epi_metrics.csv": "episodes.csv",
    "_step_loss.png": "step_loss.png",
    "_epi_loss.png": "epi_loss.png",
    "_total_loss.png": "total_loss.png",
    "_validation.csv": "validation.csv",
    "_validation.png": "validation.png",
}


def new_run(log_root):
    now = datetime.now(JST)
    parent = Path(log_root) / now.strftime("%Y%m%d") / "MyNetwork_train" / "SparsePCGC"
    parent.mkdir(parents=True, exist_ok=True)
    return Path(
        tempfile.mkdtemp(prefix=now.strftime("%H%M%S") + "_route10_", dir=parent)
    )


def publish_logs(run, log_root, extra=None):
    """日付別フォルダ直下に時刻付きのログと図を公開する。"""
    run = run.resolve()
    parent = run.parent
    stamp = re.match(r"^(\d{6})_route10(?:_|$)", run.name)
    if (
        stamp
        and parent.name == "SparsePCGC"
        and parent.parent.name == "MyNetwork_train"
        and re.fullmatch(r"\d{8}", parent.parent.parent.name)
    ):
        prefix = stamp[1] + "_route10"
    else:
        when = datetime.fromtimestamp((run / "config.json").stat().st_mtime, JST)
        parent = Path(log_root).expanduser().resolve() / when.strftime(
            "%Y%m%d/MyNetwork_train/SparsePCGC"
        )
        prefix = when.strftime("%H%M%S_route10")
    parent.mkdir(parents=True, exist_ok=True)

    def same(link, target):
        return link.is_symlink() and link.resolve() == target

    # ログのリンクを先に確保し、同じ秒に起動したrunと既存のRoute1出力を保護する。
    index = 0
    files = {**DATED_FILES, **(extra or {})}
    while True:
        name = prefix if index == 0 else f"{prefix}_{index:02d}"
        paths = {file: parent / (name + suffix) for suffix, file in files.items()}
        if any(
            (link.exists() or link.is_symlink()) and not same(link, run / file)
            for file, link in paths.items()
        ):
            index += 1
            continue
        console = paths["MyNetwork_train.txt"]
        try:
            if not same(console, run / "MyNetwork_train.txt"):
                console.symlink_to(run / "MyNetwork_train.txt")
        except FileExistsError:
            index += 1
            continue
        for file, link in paths.items():
            if not same(link, run / file):
                link.symlink_to(run / file)
        return paths


def save_csv(path, rows):
    if not rows:
        return
    columns = list(dict.fromkeys(k for row in rows for k in row))
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def episodes(rows, length, *, extra_metrics=()):
    out = []
    for off in range(0, len(rows), length):
        current = rows[off : off + length]
        if len(current) != length:
            break
        averaged = {}
        for key in (
            "loss",
            "reward",
            "pg",
            "rank",
            "retain",
            "scorer",
            "compression_pct",
            "entropy",
            "epsilon",
            "temperature",
            "grad",
            "new_actual",
            "clip",
            "candidate_mean",
            "candidate_best",
            "improved",
            "seconds",
        ) + extra_metrics:
            vals = [float(row[key]) for row in current if row.get(key) is not None]
            averaged[key] = sum(vals) / len(vals) if vals else None
        counts = {
            f"family_{f}": sum(row["family"] == f for row in current) / len(current)
            for f in ("Keep", "merge", "restore")
        }
        out.append(
            dict(
                episode=off // length + 1,
                step=current[-1]["step"],
                **averaged,
                **counts,
            )
        )
    return out


def log(run, event):
    line = json.dumps(event, ensure_ascii=False, allow_nan=False)
    print(line, flush=True)
    with (run / "MyNetwork_train.txt").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def repair_log(run, history):
    path = run / "MyNetwork_train.txt"
    tmp = run / "MyNetwork_train.tmp"
    with tmp.open("w", encoding="utf-8") as f:
        for row in history:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def plot(run, *, validation_only=False, extra_groups=(), episode_averages=False):
    import numpy as np
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def draw(csv_name, png, index, groups, window):
        path = run / csv_name
        if not path.is_file():
            return
        with path.open() as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return
        fig, axes = plt.subplots(
            len(groups), 1, sharex=True, figsize=(10, 2.5 * len(groups)), squeeze=False
        )
        x = np.array([float(row[index]) for row in rows])
        for ax, names in zip(axes.ravel(), groups):
            for name in names:
                column = "reward" if name == "rd_loss" else name
                y = np.array(
                    [
                        float(row[column]) if row.get(column, "") else np.nan
                        for row in rows
                    ]
                )
                label = "Total loss" if name == "loss" else name
                if name == "rd_loss":
                    # 報酬を最小化方向に表示する。評価範囲外の既存ペナルティも含む。
                    y = -y
                    label = "RD loss (-reward)"
                if not np.isfinite(y).any():
                    continue
                ax.plot(x, y, label=label, marker=".", linewidth=1)
                if window and len(y) >= window:
                    sm = [
                        np.nanmean(y[i - window + 1 : i + 1])
                        if np.isfinite(y[i - window + 1 : i + 1]).any()
                        else np.nan
                        for i in range(window - 1, len(y))
                    ]
                    ax.plot(x[window - 1 :], sm, "--", label=f"{label} mean {window}")
            if ax.lines:
                ax.legend(loc="best", fontsize="small")
            ax.grid(alpha=0.22)
        xlabel = (
            "Step (episode end)"
            if csv_name == "episodes.csv" and index == "step"
            else index
        )
        axes[-1, 0].set_xlabel(xlabel)
        fig.tight_layout()
        tmp = run / (png + ".tmp")
        fig.savefig(tmp, format="png", dpi=110)
        plt.close(fig)
        tmp.replace(run / png)

    groups = (
        ("loss", "pg", "rank", "retain", "scorer"),
        ("compression_pct",),
        ("rd_loss",),
        ("improved", "candidate_mean", "candidate_best"),
        ("epsilon", "temperature", "entropy"),
        ("grad", "clip"),
    ) + extra_groups
    if not validation_only:
        source = "episodes.csv" if episode_averages else "training.csv"
        window = 0 if episode_averages else 16
        draw(source, "step_loss.png", "step", groups, window)
        draw(source, "total_loss.png", "step", (("loss",),), window)
        draw(
            "episodes.csv",
            "epi_loss.png",
            "episode",
            groups + (("family_Keep", "family_merge", "family_restore"),),
            0,
        )
    draw("validation.csv", "validation.png", "step", (("d1", "d2"),), 0)
