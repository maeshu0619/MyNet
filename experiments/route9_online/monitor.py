"""オンラインRoute9の実測記録をEpisode単位で集計・表示する。"""

from datetime import datetime
from pathlib import Path
import traceback

from experiments.route9.monitor import JST, atomic_csv, atomic_json, preserve_rng
from experiments.route9_joint.common import read_json

FIELDS = {
    "average_rate": "Actual compression loss (%)",
    "average_reward": "Actual RD reward",
    "actor_loss": "Actor loss",
    "value_loss": "Value loss",
    "regret": "Selection regret",
    "novel": "New proposals",
}
GROUPS = ("fixed", "development")


def stamp():
    return datetime.now(JST).strftime("%Y/%m/%d %H:%M:%S JST")


class Monitor:
    def __init__(self, run, steps=None):
        self.root = Path(run)
        self.out = self.root / "monitor"
        self.out.mkdir(exist_ok=True)
        self.settings = self.out / "settings.json"
        prior = (
            read_json(self.settings)["steps_per_episode"]
            if self.settings.exists()
            else None
        )
        if steps is not None and (steps < 1 or (prior is not None and prior != steps)):
            raise ValueError("--steps-per-episodeは正の整数。再開時は既存のEpisode幅に合わせてください")
        self.steps = steps if steps is not None else prior or 16
        if prior is None:
            atomic_json(self.settings, {"steps_per_episode": self.steps})

    def position(self, update):
        ep, step = divmod(update - 1, self.steps)
        return ep + 1, step + 1

    def episode_rows(self, data):
        grouped = {}
        for row in data:
            ep, n = self.position(row["update"])
            grouped.setdefault(ep, {})[n] = row
        result = []
        for ep, rows in sorted(grouped.items()):
            values = list(rows.values())
            summary = dict(
                episode=ep, updates=len(values), complete=len(rows) == self.steps
            )
            for key in (*FIELDS, "seconds", "actor_grad", "value_grad"):
                a = [r[key] for r in values if r.get(key) is not None]
                summary["mean_" + key] = sum(a) / len(a) if a else None
            for key in (
                "novel",
                "positives",
                "new_actual",
                "reused",
                "actor_clipped",
                "outside",
            ):
                summary["total_" + key] = sum(r.get(key, 0) for r in values)
            result.append(summary)
        return result

    def write(self, data, render=False, strict=True):
        flat = []
        for r in data:
            ep, n = self.position(r["update"])
            row = {k: v for k, v in r.items() if not isinstance(v, (dict, list, tuple))}
            flat.append(
                dict(
                    row,
                    episode=ep,
                    step_in_episode=n,
                    **{"sampled_" + k: v for k, v in r["settings"].items()},
                )
            )
        atomic_csv(self.root / "training.csv", flat)
        eps = self.episode_rows(data)
        atomic_csv(self.root / "episodes.csv", eps)
        if not render:
            return
        validations = [
            read_json(p)
            for p in sorted((self.root / "validation").glob("*/*/summary.json"))
        ]
        validations.sort(key=lambda row: (row["update"], row["group"]))
        validation_rows = []
        for r in validations:
            fields = {
                f"{out}_{metric}": (r.get(key) or {}).get(metric)
                for out, key in (
                    ("akima", "score"),
                    ("pchip", "pchip"),
                    ("root_akima", "root"),
                )
                for metric in ("d1", "d2")
            }
            validation_rows.append(dict(r, **fields))
        atomic_csv(self.root / "validation.csv", validation_rows)
        try:
            with preserve_rng():
                self.plot(data, eps, validations)
        except (OSError, RuntimeError, ImportError, ValueError):
            if strict:
                raise
            with (self.out / "plot_errors.log").open("a") as log:
                traceback.print_exc(file=log)
            print(f"MONITOR 図の保存に失敗。詳細は {self.out / 'plot_errors.log'}", flush=True)

    def record(self, data, target, limit):
        r = data[-1]
        ep, n = self.position(r["update"])
        print(
            f"Epi{ep}/Step{n}:{r['seconds']:.4f}s | {stamp()} | "
            f"UPDATE {r['update']}/{target} q={r['voxel']:g} "
            f"Actual={r['average_rate']:+.4f}% RD={r['average_reward']:+.5f} "
            f"new={r['novel']} dual={r['positives']} "
            f"phase={r['settings']['phase']}->{r['next_phase']} actual={r['spent']}/{limit}",
            flush=True,
        )
        self.write(
            data, render=n == self.steps or r["update"] in (1, target), strict=False
        )
        if n == self.steps:
            summary = self.episode_rows(data)[-1]
            print(
                f"Epi{ep} 完了 | Actual平均={summary['mean_average_rate']:+.4f}% "
                f"RD平均={summary['mean_average_reward']:+.5f} "
                f"新規改善候補={summary['total_positives']} "
                f"図={self.root / 'episode_losses.png'}",
                flush=True,
            )

    def plot(self, data, episodes, validations):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        def save(fig, name):
            path = self.root / name
            tmp = path.with_suffix(".tmp")
            try:
                fig.tight_layout()
                fig.savefig(tmp, format="png", dpi=130)
                tmp.replace(path)
            finally:
                plt.close(fig)

        keys = ("average_rate", "average_reward", "regret", "novel")
        fig, axes = plt.subplots(len(keys) + 1, 1, figsize=(10, 12))
        for ax, key in zip(axes, keys):
            x = [r["update"] for r in data]
            y = [r[key] for r in data]
            if x:
                ax.plot(x, y, alpha=0.45, label="Raw update")
                ax.plot(
                    x,
                    [
                        sum(y[max(0, i - 15) : i + 1]) / min(i + 1, 16)
                        for i in range(len(y))
                    ],
                    label="Trailing 16 updates",
                )
                ax.legend(loc="best")
            ax.set_ylabel(FIELDS[key])
            ax.set_xlabel("Update")
        bd = axes[-1]
        for group in GROUPS:
            rows = [r for r in validations if r["group"] == group and r["score"]]
            for metric in ("d1", "d2"):
                if rows:
                    bd.plot(
                        [r["update"] for r in rows],
                        [r["score"][metric] for r in rows],
                        "o-",
                        label=f"{group} {metric.upper()}",
                    )
        if bd.has_data():
            bd.legend()
        else:
            bd.text(
                0.5,
                0.5,
                "No completed formal validation",
                transform=bd.transAxes,
                ha="center",
            )
        bd.set(xlabel="Update", ylabel="Akima BD-rate (%)")
        save(fig, "progress.png")

        metrics = ("average_rate", "average_reward", "actor_loss", "value_loss")
        fig, axes = plt.subplots(len(metrics), 1, figsize=(10, 10), sharex=True)
        for ax, key in zip(axes, metrics):
            rows = [
                r for r in episodes if r["complete"] and r["mean_" + key] is not None
            ]
            if rows:
                ax.plot(
                    [r["episode"] for r in rows], [r["mean_" + key] for r in rows], "o-"
                )
            else:
                ax.text(
                    0.5,
                    0.5,
                    "No completed episodes",
                    transform=ax.transAxes,
                    ha="center",
                )
            ax.set_ylabel(FIELDS[key])
        if any(r["complete"] for r in episodes):
            axes[-1].set_xticks(
                [r["episode"] for r in episodes if r["complete"]][
                    :: max(1, len(episodes) // 8)
                ]
            )
        axes[-1].set_xlabel("Episode")
        save(fig, "episode_losses.png")
