"""確定した更新の履歴からCSVと無平滑の図を作り直す。"""

import json
import traceback

from experiments.route9.monitor import atomic_csv, fmt, preserve_rng
from experiments.route9_online.monitor import Monitor as OnlineMonitor, stamp
from experiments.route9_online.run import log_line


PANELS = (
    ("Actual compression loss (%)", ("average_rate", "selected_rate")),
    ("Equal-quality RD gain", ("rd_d1", "rd_d2", "selected_reward", "regret")),
    ("Loss", ("actor_loss", "value_loss")),
    ("Gradient L2", ("actor_grad", "value_grad")),
    ("Optimizer update L2", ("actor_update", "value_update")),
    ("Proposal discovery", ("discovery_rate", "legal_rate")),
    ("Exploration", ("next_phase", "epsilon")),
)


class Monitor(OnlineMonitor):
    def restore_log(self, history):
        # checkpointを正本とし、保存と追記の間で止まっても欠番を復元する。
        if [r["update"] for r in history] != list(range(1, len(history) + 1)):
            raise ValueError("checkpoint内の更新番号に欠落または重複")
        out = self.root / "training.jsonl"
        tmp = out.with_suffix(".tmp")
        with tmp.open("w") as stream:
            stream.writelines(log_line(row) for row in history)
        tmp.replace(out)

    def episode_rows(self, data):
        summaries = super().episode_rows(data)
        for i, episode in enumerate(summaries):
            batch = data[i * self.steps : (i + 1) * self.steps]
            for _, keys in PANELS:
                for key in keys:
                    values = [r[key] for r in batch if r.get(key) is not None]
                    episode["mean_" + key] = (
                        sum(values) / len(values) if values else None
                    )
            for key in (
                "opportunity",
                "selection_success",
                "wrong_accept",
                "unknown_accept",
                "misrank",
                "margin_reject",
            ):
                episode["total_" + key] = sum(r[key] for r in batch)
        return summaries

    def append(self, history, target, limit):
        row = history[-1]
        with (self.root / "training.jsonl").open("a") as stream:
            stream.write(log_line(row))
        ep, n = self.position(row["update"])
        print(
            f"Epi{ep}/Step{n}:{row['seconds']:.3f}s | {stamp()} | "
            f"UPDATE {row['update']}/{target} {row['frame']} q={row['voxel']:g} "
            f"Actual={fmt(row['average_rate'])}% D1={fmt(row['rd_d1'])} D2={fmt(row['rd_d2'])} "
            f"Actor loss/grad/update={fmt(row['actor_loss'])}/{fmt(row['actor_grad'])}/{fmt(row['actor_update'])} "
            f"Scorer loss/grad/update={fmt(row['value_loss'])}/{fmt(row['value_grad'])}/{fmt(row['value_update'])} "
            f"Phase={row['settings']['phase']}->{row['next_phase']} eps={row['epsilon']:.3f} "
            f"Actual={row['new_actual']} cache={row['reused']} budget={row['spent']}/{limit} "
            f"new={row['novel']} good={row['positives']} legal={row['legal']}/{row['behavior_count']} "
            f"pick={row['selected_candidate']} regret={fmt(row['regret'])} "
            f"clip={int(row['actor_clipped'])}/{int(row['value_clipped'])}",
            flush=True,
        )
        action_summary = []
        for a in row["actions"]:
            action_summary.append(
                {
                    "i": a["index"],
                    "src": a["source"],
                    "kind": a["family"],
                    "where": a.get("where"),
                    "amount": a.get("amount"),
                    "legal": a["realized"],
                    "pred": a["predicted_axes"],
                    "actual": a["axes"],
                    "bits": a["bits"],
                    "selected": a.get("selected", False),
                }
            )
        print("CANDIDATES", json.dumps(action_summary, ensure_ascii=False), flush=True)
        self.render(history, n == self.steps or row["update"] in (1, target))

    def render(self, history, plots, strict=False):
        try:
            with preserve_rng():
                self.write(history, render=plots, strict=True)
                rows = []
                for r in history:
                    for a in r["actions"]:
                        rows.append(
                            dict(
                                update=r["update"],
                                frame=r["frame"],
                                voxel=r["voxel"],
                                **{
                                    k: json.dumps(v)
                                    if isinstance(v, (list, dict, tuple))
                                    else v
                                    for k, v in a.items()
                                },
                            )
                        )
                atomic_csv(self.root / "candidates.csv", rows)
        except (OSError, RuntimeError, ImportError, ValueError):
            if strict:
                raise
            with (self.out / "plot_errors.log").open("a") as stream:
                traceback.print_exc(file=stream)
            print("MONITOR CSV・図の保存に失敗。checkpointから再生成できます。", flush=True)

    def plot(self, data, episodes, validations):
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for episode_mode, rows, filename in (
            (False, data, "progress.png"),
            (True, episodes, "episode_losses.png"),
        ):
            fig, axs = plt.subplots(len(PANELS) + 1, 1, figsize=(11, 17))
            x_key = "episode" if episode_mode else "update"
            prefix = "mean_" if episode_mode else ""
            for ax, (label, keys) in zip(axs, PANELS):
                for key in keys:
                    x = [r[x_key] for r in rows]
                    y = [r.get(prefix + key) for r in rows]
                    if any(v is not None for v in y):
                        ax.plot(
                            x,
                            [float("nan") if v is None else v for v in y],
                            "o-",
                            ms=2.5,
                            label=key,
                        )
                if ax.has_data():
                    ax.legend(loc="best", fontsize=8)
                ax.set(
                    xlabel="Episode (partial mean included)"
                    if episode_mode
                    else "Update",
                    ylabel=label,
                )
                ax.grid(alpha=0.18)
            ax = axs[-1]
            for group in ("fixed", "development"):
                subset = [r for r in validations if r["group"] == group and r["score"]]
                if subset:
                    for axis in ("d1", "d2"):
                        ax.plot(
                            [r["update"] for r in subset],
                            [r["score"][axis] for r in subset],
                            "o-",
                            label=f"{group} {axis.upper()}",
                        )
            if ax.has_data():
                ax.legend()
            ax.set(xlabel="Update", ylabel="Akima BD-rate (%)")
            path = self.root / filename
            temp = path.with_suffix(".tmp")
            try:
                fig.tight_layout()
                fig.savefig(temp, format="png", dpi=135)
                temp.replace(path)
            finally:
                plt.close(fig)
