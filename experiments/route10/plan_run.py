"""独立Route10 Plan実験。新規Actualと確認済み教師で完了行動の選択を学ぶ。"""

import argparse
import ast
import csv
import json
from functools import partial
from pathlib import Path
from shlex import quote
from statistics import mean
import time

import numpy as np
import torch

from experiments.route8.rd import curves
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_worker import FastWorker
from experiments.route9.run import atomic_json
from experiments.route9_count_joint.collect import signature
from experiments.route9_joint.common import worker_for
from experiments.route9_online.run import LimitReached, lock
from experiments.route9_precision.study import compare
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_patch_rd.patch import apply
from experiments.route9_allseries.baseline import freeze
from utils.bdrate.io import sha256, write_geometry

from .data import Corpus, MIN_WIDTH
from .evaluation import pair
from .learning import task
from .monitor import episodes, log, new_run, plot, publish_logs, repair_log, save_csv
from .plan_policy import (
    Plan,
    PlanNet,
    choose,
    explore_weights,
    make_bank,
    measured_losses,
    schedule,
)
from .proposal import Space
from .preview import Preview

SCHEMA = "route10-plan-v1"
PROBE = (("longdress", 2.25), ("soldier", 3.0), ("sarah", 2.25))
PROBE_EDITS = 5
RD_POINTS = 9
INTERNAL_SERIES = 4
PROBE_FILES = {
    "_policy_probe.csv": "policy_probe.csv",
    "_policy_probe.png": "policy_probe.png",
    "_run_status.json": "run_status.json",
}
DISCOVERY_PLOTS = (("novel", "novel_improved"), ("bank_size",))
DISCOVERY_METRICS = tuple(key for group in DISCOVERY_PLOTS for key in group)
DEFAULT_EPISODE_STEPS = 100
plot_training = partial(plot, extra_groups=DISCOVERY_PLOTS, episode_averages=True)


def planned_train_budget(root, cfg, episodes, completed, spent):
    steps = cfg["steps"]
    total = episodes * steps
    # 1更新に最大1件。固定候補表は初回の測定を全Episodeで再利用する。
    probe_pending = sum(
        not (root / "probe_bank" / series / str(q) / "actual.json").is_file()
        for series, q in PROBE
    )
    period = steps * cfg.get("validate_every", 0)
    pending = 0
    if period:
        pending = max(0, total // period - completed // period)
        if completed and completed % period == 0:
            summary = root / "validation" / f"{completed:06d}" / "summary.json"
            pending += int(not summary.is_file())
    return (
        spent
        + max(0, total - completed)
        + PROBE_EDITS * probe_pending
        + RD_POINTS * INTERNAL_SERIES * pending
    )


def load_experience(root, corpus, cfg):
    if not cfg.get("experience_sha256"):
        return {}
    path = root / "experience.csv"
    split_path = root / "experience_split.json"
    if sha256(path) != cfg["experience_sha256"] or (
        cfg.get("experience_split_sha256")
        and sha256(split_path) != cfg["experience_split_sha256"]
    ):
        raise ValueError("保存済みActual経験のhashが不一致")
    old = json.loads(split_path.read_text())["train"]
    allowed = {
        name
        for name, r in corpus.groups["train"].items()
        if name in old
        and r["entry"]["source_sha256"] == old[name]["entry"]["source_sha256"]
    }
    result = {}
    with path.open() as f:
        for row in csv.DictReader(f):
            if (
                row["series"] not in allowed
                or row["reward_status"] != "actual"
                or row["family"] not in ("merge", "restore")
            ):
                continue
            source = tuple(sorted(map(tuple, ast.literal_eval(row["source"]))))
            dest = (
                tuple(sorted(map(tuple, ast.literal_eval(row["destination"]))))
                if row["family"] == "restore"
                else ()
            )
            axes = ast.literal_eval(row["axes"])
            if axes is None or len(axes) != 2 or not np.isfinite(axes).all():
                continue
            key = f'{row["series"]}/{float(row["q"])}'
            result.setdefault(key, {})[source, dest] = (
                [-float(x) for x in axes],
                int(row["bits"]),
            )
    return result


class PlanCorpus(Corpus):
    state_capacity = 12

    def close(self):
        rates = getattr(self, "rate_preview", None)
        if rates is not None:
            rates.close()
        super().close()

    def exact_rate(self, state, index, plan):
        if not plan.moves:
            return 0.0
        folder = self.root / "plan_rate" / state.name / str(state.q) / str(index)
        saved = folder / "bits.json"
        if saved.is_file():
            bits = json.loads(saved.read_text())
        else:
            if not hasattr(self, "rate_preview"):
                self.rate_preview = Preview(self.root)
                self.rate_preview.start(direct_sr=False)
            folder.mkdir(parents=True, exist_ok=True)
            grid = folder / "grid.ply"
            write_geometry(grid, apply(state.plan_grid, plan.moves))
            worker = self.rate_preview
            worker.proc.stdin.write(
                json.dumps([str(grid), str(folder / "order.npy")]) + "\n"
            )
            worker.proc.stdin.flush()
            bits = worker.reply()["result"]["predicted_bits"]
            atomic_json(saved, bits)
        return float(100 * np.log(bits / state.anchor["bits"]))

    def bank(self, state, expanded, standalone=False):
        if hasattr(state, "plan_bank"):
            return state.plan_bank
        if state.q < MIN_WIDTH:
            state.plan_bank = [Plan("Keep", 0, (), (), [0.0] * 19)]
            return state.plan_bank
        with np.load(state.anchor["actual"]["native_context"]) as f:
            space = Space(
                get_grid(state.anchor),
                get_grid(state.root),
                (f["coords"], f["probability"]),
                np.asarray(state.sig["origin"]),
                state.q,
                state.anchor["bits"],
                state.rng_seed,
                expanded=expanded,
            )
        state.plan_bank = make_bank(space, state.rng_seed, standalone=standalone)
        state.plan_grid = space.points
        return state.plan_bank

    def measure_plan(self, state, plan):
        if not plan.moves:
            return state.anchor, [0.0, 0.0], "keep"
        points = apply(state.plan_grid, plan.moves)
        env = self.envs.get(state.record)
        env.frame.base, env.ready, env.v = state.gt, True, state.q
        before = self.budget.used
        row = env.encode(points)
        self.hits += int(before == self.budget.used)
        check = signature(row)
        expected = unique_rows(
            ((points - np.asarray(check["origin"], dtype=np.int64)) // 4)
        )
        ordered = np.load(row["actual"]["low"])
        counts = (
            [len(points), len(unique_rows(points // 2))]
            if plan.family in ("add", "prune")
            else state.sig["counts"]
        )
        if (
            check["origin"] != state.sig["origin"]
            or check["counts"] != counts
            or check["width"] != state.sig["width"]
            or not np.array_equal(expected, unique_rows(ordered[:, 1:]))
        ):
            raise ValueError("Planの合法性またはNative復号入力の不一致")
        axes = compare(state.gt, state.anchor, row)
        return (
            row,
            [-v for v in axes] if axes is not None else None,
            "actual" if axes is not None else "outside",
        )


def probe(root, corpus, model, cfg, step):
    """凍結候補の順位を測る。ここで測った品質は更新へ渡さない。"""
    records = []
    for name, q in PROBE:
        state = corpus.state(name, q, cfg["seed"])
        plans = corpus.bank(
            state, cfg["pool"] == "expanded", cfg.get("standalone", False)
        )
        manifest = root / "probe_bank" / name / str(q)
        manifest.mkdir(parents=True, exist_ok=True)
        rng = np.random.default_rng(241)
        n = min(len(plans) - 1, PROBE_EDITS)
        ids = sorted((rng.choice(len(plans) - 1, n, replace=False) + 1).tolist())
        # 無編集も対照に含む。
        ids.insert(0, 0)
        freeze(manifest / "candidates.json", [plans[i].row() for i in ids])
        actuals = manifest / "actual.json"
        if not actuals.exists():
            result = []
            for i in ids:
                row, gain, status = corpus.measure_plan(state, plans[i])
                result.append(
                    dict(
                        id=i,
                        gain=gain,
                        status=status,
                        bits=row["bits"],
                        d1=row["d1_psnr"],
                        d2=row["d2_psnr"],
                    )
                )
            atomic_json(actuals, result)
        result = json.loads(actuals.read_text())
        known = {r["id"]: r for r in result if r["gain"] is not None}
        local = [plans[i] for i in ids]
        rates = (
            [corpus.exact_rate(state, i, plans[i]) for i in ids]
            if model.exact_rate
            else None
        )
        if rates is not None:
            for r, rate in zip(result, rates):
                if not np.isclose(
                    rate,
                    100 * np.log(r["bits"] / state.anchor["bits"]),
                    rtol=0,
                    atol=1e-8,
                ):
                    raise ValueError("SOPA確定長とActualの総物理bitsが不一致")
        selected, top2, estimates = choose(
            model, local, (lambda _: rates) if rates is not None else None
        )
        chosen = ids[selected]
        chosen_gain = min(known[chosen]["gain"]) if chosen in known else None
        best = max(min(r["gain"]) for r in known.values())
        with torch.no_grad():
            probabilities = (
                model(torch.tensor([p.vector for p in local]))[0]
                .softmax(dim=0)
                .tolist()
            )
            fixed_rows = [
                dict(
                    x=plans[i].vector,
                    gain=r["gain"],
                    rate=rates[ids.index(i)] if rates is not None else 0.0,
                )
                for i, r in known.items()
            ]
            fixed_rank, fixed_pred = (
                [float(v) for v in measured_losses(model, fixed_rows, "plan_pair")]
                if len(fixed_rows) > 1
                else (None, None)
            )
        best_edits = {
            i
            for i, r in known.items()
            if i != 0 and best > 0 and min(r["gain"]) >= best - 1e-8
        }
        edit_ranks = [ids[i] for i in top2]
        records.append(
            dict(
                series=name,
                q=q,
                selected=chosen,
                top2=edit_ranks,
                selected_gain=chosen_gain,
                regret=best - chosen_gain if chosen_gain is not None else None,
                known=len(known),
                best_gain=best,
                selected_improved=int(chosen_gain is not None and chosen_gain > 0),
                top2_improved=sum(
                    i in known and min(known[i]["gain"]) > 0 for i in edit_ranks
                ),
                initial_positive=[
                    i for i in edit_ranks if i in known and min(known[i]["gain"]) > 0
                ],
                best_edit_probability=sum(
                    probabilities[ids.index(i)] for i in best_edits
                ),
                best_edits=list(sorted(best_edits)),
                top2_gains=[min(known[i]["gain"]) for i in edit_ranks if i in known],
                fixed_rank=fixed_rank,
                fixed_pred=fixed_pred,
                scorer_mae=mean(
                    abs(estimates[ids.index(i)][j] - r["gain"][j])
                    for i, r in known.items()
                    if i != 0
                    for j in (0, 1)
                )
                if len(known) > 1
                else None,
            )
        )
    path = root / "policy_probe" / f"{step:06d}.json"
    path.parent.mkdir(exist_ok=True)
    atomic_json(path, records)
    rows = []
    start = json.loads((path.parent / "000000.json").read_text())
    for snapshot in sorted(path.parent.glob("*.json")):
        states = json.loads(snapshot.read_text())
        row = {"step": int(snapshot.stem)}
        for k in (
            "selected_gain",
            "regret",
            "selected_improved",
            "top2_improved",
            "scorer_mae",
            "best_edit_probability",
            "fixed_rank",
            "fixed_pred",
        ):
            values = [v[k] for v in states if v.get(k) is not None]
            row[k] = mean(values) if values else None
        values = [x for v in states for x in v["top2_gains"]]
        row["proposal_gain"] = mean(values) if values else None
        row["valid_selected"] = sum(v["selected_gain"] is not None for v in states)
        positives = [
            (v["series"], i) for v in start for i in v.get("initial_positive", ())
        ]
        row["initial_positive_retained"] = (
            sum(
                i in next(v["top2"] for v in states if v["series"] == n)
                for n, i in positives
            )
            / len(positives)
            if positives
            else None
        )
        rows.append(row)
    save_csv(root / "policy_probe.csv", rows)


def evaluate(root, corpus, model, cfg, group, subset):
    groups = dict(corpus.groups, **corpus.formal)
    names = subset or (
        list(groups[group])
        if group != "allseries"
        else [n for n, r in corpus.records.items() if n == r["entry"]["sequence"]]
    )
    out = {}
    csv_rows = []
    for name in names:
        gt, keep, final = [], [], []
        for q in corpus.records[name]["entry"]["voxels"]:
            print("Plan 9pt", name, q, flush=True)
            s = corpus.state(name, q, cfg["seed"])
            plans = corpus.bank(
                s, cfg["pool"] == "expanded", cfg.get("standalone", False)
            )

            def rates(ids):
                return [
                    corpus.exact_rate(s, j, plans[j]) if j in ids else 0.0
                    for j in range(len(plans))
                ]

            idx, proposals, _ = choose(
                model, plans, rates if model.exact_rate else None
            )
            row, axes, status = corpus.measure_plan(s, plans[idx])
            if model.exact_rate and not np.isclose(
                corpus.exact_rate(s, idx, plans[idx]),
                100 * np.log(row["bits"] / s.anchor["bits"]),
                rtol=0,
                atol=1e-8,
            ):
                raise ValueError("採択Planの予測総物理bitsが不一致")
            gt.append(next(x for x in s.gt if x["voxel_size"] == q))
            keep.append(s.anchor)
            final.append(row)
            csv_rows.append(
                dict(
                    series=name,
                    q=q,
                    bits=row["bits"],
                    d1=row["d1_psnr"],
                    d2=row["d2_psnr"],
                    gain=axes,
                    status=status,
                    top2=proposals,
                    **plans[idx].row(),
                )
            )
        out[name] = dict(base=curves(gt, keep), network=curves(gt, final))
    strict = [pair(r["network"], "akima") for r in out.values()]
    valid = [x for x in strict if x is not None]
    save_csv(root / "rd_points.csv", csv_rows)
    summary = dict(
        per_series=out,
        strict_count=len(valid),
        strict_mean=np.mean(valid, axis=0).tolist() if valid else None,
    )
    atomic_json(root / "summary.json", summary)
    return summary


def main(argv, *, selection=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("train", "evaluate", "plot"), default="train")
    p.add_argument("--run-root", type=Path)
    p.add_argument("--log-root", type=Path, default=Path("/data/maejima/log"))
    p.add_argument("--output", type=Path)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--episodes", type=int, default=2)
    p.add_argument(
        "--steps-per-episode",
        type=int,
        default=DEFAULT_EPISODE_STEPS,
        help="新規runの1 EpisodeのStep数（既定100）",
    )
    p.add_argument("--schedule-steps", type=int)
    p.add_argument("--validate-every", type=int, default=0)
    p.add_argument("--exploration", type=float, default=0.85)
    p.add_argument(
        "--objective", choices=("plan_pair", "plan_kl", "frozen"), default="plan_pair"
    )
    p.add_argument("--pool", choices=("expanded", "legacy"), default="expanded")
    p.add_argument("--no-focus", action="store_true")
    p.add_argument("--reference-gain", action="store_true")
    p.add_argument("--exact-rate", action="store_true")
    p.add_argument("--standalone-edits", action="store_true")
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--lr", type=float, default=0.003)
    p.add_argument("--budget", type=int, help="新規Actualの通算上限。省略時は実行計画から算出。")
    p.add_argument("--native-backend", choices=("cpu", "hybrid"), default="hybrid")
    p.add_argument("--reuse-run", type=Path, action="append", default=[])
    p.add_argument("--experience-run", type=Path)
    p.add_argument("--train-widths", type=float, nargs="+", default=[2.25, 3.0])
    p.add_argument(
        "--group",
        choices=("internal", "allseries", "fixed", "development"),
        default="internal",
    )
    p.add_argument("--series", nargs="+")
    if selection is not None:
        selection.add_arguments(p)
    a = p.parse_args(argv)
    total = a.episodes * a.steps_per_episode
    if (
        min(
            a.episodes,
            a.steps_per_episode,
            a.schedule_steps if a.schedule_steps is not None else total,
        )
        < 1
        or not 0.08 <= a.exploration <= 1
        or not np.isfinite(a.lr)
        or a.lr <= 0
        or a.validate_every < 0
        or (a.budget is not None and a.budget < 0)
        or not 0 <= a.seed < 2 ** 32
        or not set(a.train_widths) <= {1.75, 2.0, 2.25, 2.5, 3.0, 4.0}
    ):
        p.error("更新数、学習率、探索率を確認してください")
    if (a.mode != "train" or a.resume) and a.run_root is None:
        p.error("--run-root が必要")
    if a.mode == "evaluate" and not a.output:
        p.error("--output が必要")
    root = a.run_root.resolve() if a.run_root else new_run(a.log_root)
    root.mkdir(parents=True, exist_ok=True)
    cfg_path = root / "config.json"
    schema = SCHEMA if selection is None else selection.SCHEMA
    if a.resume or a.mode != "train":
        if not cfg_path.is_file():
            p.error("保存済み設定が必要")
        cfg = json.loads(cfg_path.read_text())
        if cfg.get("schema") != schema:
            p.error("Plan実験のrunを指定してください")
    else:
        if any(root.iterdir()):
            p.error("空の実行先を指定してください")
        cfg = dict(
            schema=schema,
            steps=a.steps_per_episode,
            horizon=a.schedule_steps or total,
            objective=a.objective,
            pool=a.pool,
            lr=a.lr,
            exploration=a.exploration,
            seed=a.seed,
            widths=a.train_widths,
            backend=a.native_backend,
            validate_every=a.validate_every,
            focus=not a.no_focus,
            reference_gain=a.reference_gain,
            exact_rate=a.exact_rate,
            standalone=a.standalone_edits,
        )
        if selection is not None:
            cfg.update(selection.configuration(a))
    with lock(root):
        if a.mode == "plot":
            plot_training(root)
            plot_probe(root)
            publish_logs(root, a.log_root, PROBE_FILES)
            return
        if not a.resume and a.mode == "train" and cfg_path.exists():
            p.error("既存runには --resume が必要")
        if a.experience_run and a.mode == "train" and not a.resume:
            experience = a.experience_run.resolve()
            if (
                json.loads((experience / "config.json").read_text()).get("schema")
                != "route10-v2"
            ):
                p.error("保存済みRoute10 Actualを指定してください")
            # 実行中のrunからも、原子的なCSV置換の一版だけを読む。
            (root / "experience.csv").write_bytes(
                (experience / "training.csv").read_bytes()
            )
            (root / "experience_split.json").write_bytes(
                (experience / "split.json").read_bytes()
            )
            cfg.update(
                experience_sha256=sha256(root / "experience.csv"),
                experience_split_sha256=sha256(root / "experience_split.json"),
                experience_source=str(experience),
            )
        freeze(cfg_path, cfg)
        torch.set_num_threads(2)
        torch.manual_seed(cfg["seed"])
        gen = torch.Generator().manual_seed(cfg["seed"])
        model = PlanNet(
            reference_gain=cfg.get("reference_gain", False),
            exact_rate=cfg.get("exact_rate", False),
        )
        if selection is not None and a.mode == "train" and (
            not a.resume or cfg["controlled_collection"]
        ):
            selection.initialize_model(model, cfg)
        collection_actor = (
            selection.collection_actor(model, cfg)
            if selection is not None and a.mode == "train"
            else None
        )
        opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"])
        history, archive = [], {}
        if a.resume or a.mode == "evaluate":
            if a.resume and a.checkpoint is not None:
                p.error("再開には同じrunのlatest.pthを使用します")
            latest = root / "latest.pth"
            path = a.checkpoint or (latest if latest.exists() else root / "initial.pth")
            ckpt = torch.load(path, map_location="cpu")
            if ckpt["config"] != cfg:
                raise ValueError("checkpointと保存設定が不一致")
            model.load_state_dict(ckpt["model"])
            opt.load_state_dict(ckpt["optimizer"])
            gen.set_state(ckpt["rng"])
            history, archive = ckpt["history"], ckpt["archive"]
            initial = str(path)
        else:
            initial = cfg.get(
                "selection_start", "fresh Actor and scorer; frozen Route9 reference"
            )
        ledger = root / "actual_budget.json"
        spent = json.loads(ledger.read_text())["used"] if ledger.is_file() else 0
        if a.mode == "train":
            if len(history) > a.episodes * cfg["steps"]:
                p.error("Episode上限が保存済み数未満です。--episodes は通算値です")
            planned = planned_train_budget(root, cfg, a.episodes, len(history), spent)
        else:
            planned = spent + RD_POINTS * (
                len(a.series)
                if a.series
                else (9 if a.group == "allseries" else INTERNAL_SERIES)
            )
        limit = planned if a.budget is None else a.budget
        if limit < spent:
            p.error(f"--budget は新規Actualの通算上限です。消費済みの {spent} 件以上を指定してください")
        print(
            "Route10 Plan",
            json.dumps(
                dict(
                    cfg,
                    initial=initial,
                    run_root=str(root),
                    actual_used=spent,
                    actual_limit=limit,
                    actual_limit_auto=a.budget is None,
                ),
                ensure_ascii=False,
            ),
            flush=True,
        )
        if a.mode == "train":
            repair_log(root, history)
            for key, path in publish_logs(root, a.log_root, PROBE_FILES).items():
                print(f"Route10 Plan {key}={path}", flush=True)
        worker = (
            partial(FastWorker, backend="cpu", threads=2)
            if cfg["backend"] == "cpu"
            else worker_for
        )
        corpus = PlanCorpus(
            root, limit, True, reuse=tuple(a.reuse_run), worker_factory=worker
        )
        status_path = (
            root / "run_status.json"
            if a.mode == "train"
            else a.output / "run_status.json"
        )

        def write_status(status, **extra):
            atomic_json(
                status_path,
                dict(
                    status=status,
                    mode=a.mode,
                    completed_updates=len(history),
                    actual_used=corpus.budget.used,
                    actual_limit=limit,
                    **extra,
                ),
            )

        try:
            if a.mode == "evaluate":
                a.output.mkdir(parents=True, exist_ok=False)
                freeze(
                    a.output / "checkpoint.json",
                    dict(path=str(path.resolve()), sha256=sha256(path), config=cfg),
                )
                write_status("running")
                evaluate(a.output, corpus, model, cfg, a.group, a.series)
            else:
                write_status("running")
                if selection is not None and not a.resume:
                    archive = selection.load_replay(corpus, cfg)
                train(
                    root, a.episodes, corpus, cfg, model, opt, gen, history, archive,
                    loss_fn=selection.loss if selection is not None else None,
                    collection_actor=collection_actor,
                )
            write_status("completed")
        except LimitReached:
            if a.mode == "train":
                # 失敗したStepの乱数は既に進んでいる。完了StepのCheckpointを上書きしない。
                resume_from = root / "latest.pth" if history else root / "initial.pth"
                resume = (
                    (
                        "python train.py --test_route 10 --plan-policy --resume "
                        if selection is None
                        else "python -m experiments.route10.selection_run --resume "
                    ) + f"--run-root {quote(str(root))} --episodes {a.episodes}"
                )
                if a.log_root != Path("/data/maejima/log"):
                    resume += f" --log-root {quote(str(a.log_root))}"
                for path in a.reuse_run:
                    resume += f" --reuse-run {quote(str(path))}"
                write_status(
                    "budget_paused", checkpoint=str(resume_from), resume_command=resume
                )
                print(
                    f"Route10 Plan Actual上限 {corpus.budget.used}/{limit}。完了した {len(history)} 更新を保存して一時停止しました。\n{resume}",
                    flush=True,
                )
            else:
                write_status("budget_paused")
                print(
                    f"Route10 Plan Actual上限 {corpus.budget.used}/{limit}。上限を増やし、別の --output で再評価できます。",
                    flush=True,
                )
        finally:
            corpus.close()


def plot_probe(root):
    path = root / "policy_probe.csv"
    if not path.exists():
        return
    import csv
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    with path.open() as f:
        rows = list(csv.DictReader(f))
    fig, axes = plt.subplots(4, 1, sharex=True, figsize=(10, 9))
    steps = [int(r["step"]) for r in rows]
    for ax, key in zip(
        axes, ("regret", "selected_gain", "proposal_gain", "fixed_rank")
    ):
        ax.plot(
            steps,
            [float(r[key]) if r.get(key) else float("nan") for r in rows],
            "o-",
            label=key,
        )
        ax.legend()
        ax.grid(alpha=0.25)
    axes[-1].set_xlabel("Step")
    fig.tight_layout()
    tmp = root / "policy_probe.tmp"
    fig.savefig(tmp, format="png")
    plt.close(fig)
    tmp.replace(root / "policy_probe.png")


def train(
    root, episode_limit, corpus, cfg, model, opt, gen, history, archive,
    *, loss_fn=None, collection_actor=None,
):
    def save_checkpoint(path):
        tmp = path.with_suffix(".tmp")
        torch.save(
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                rng=gen.get_state(),
                history=history,
                archive=archive,
                config=cfg,
            ),
            tmp,
        )
        tmp.replace(path)

    def validate_episode(step):
        every = cfg.get("validate_every", 0)
        if not step or not every or (step // cfg["steps"]) % every:
            return
        folder = root / "validation" / f"{step:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        if not (folder / "summary.json").is_file():
            evaluate(folder, corpus, model, cfg, "internal", None)
        records = []
        for summary in sorted(folder.parent.glob("*/summary.json")):
            values = json.loads(summary.read_text())["strict_mean"]
            if values:
                records.append(
                    dict(step=int(summary.parent.name), d1=values[0], d2=values[1])
                )
        save_csv(root / "validation.csv", records)
        plot(root, validation_only=True)

    if not history and not (root / "initial.pth").exists():
        save_checkpoint(root / "initial.pth")
    if len(history) > episode_limit * cfg["steps"]:
        raise ValueError("Episode上限が保存済み数未満")
    experience = load_experience(root, corpus, cfg)
    save_csv(root / "training.csv", history)
    save_csv(
        root / "episodes.csv",
        episodes(history, cfg["steps"], extra_metrics=DISCOVERY_METRICS),
    )
    if len(history) % cfg["steps"] == 0:
        if history:
            last_episode = root / f"episode_{len(history) // cfg['steps']:04d}.pth"
            if not last_episode.exists():
                save_checkpoint(last_episode)
            plot_training(root)
        if not (root / "policy_probe" / f"{len(history):06d}.json").exists():
            probe(root, corpus, model, cfg, len(history))
        plot_probe(root)
        validate_episode(len(history))
    time_sum = sum(x["seconds"] for x in history)
    for step in range(len(history), episode_limit * cfg["steps"]):
        start = time.perf_counter()
        name, q = task(corpus.groups["train"], step, cfg["seed"], cfg["widths"])
        state = corpus.state(name, q, cfg["seed"])
        plans = corpus.bank(
            state, cfg["pool"] == "expanded", cfg.get("standalone", False)
        )
        key = f"{name}/{q}"
        imported = 0
        if key not in archive:
            archive[key] = {0: dict(x=plans[0].vector, gain=[0.0, 0.0])}
            prior = experience.get(key, {})
            for index, plan in enumerate(plans[1:], 1):
                if plan.identity in prior:
                    gain, bits = prior[plan.identity]
                    archive[key][index] = dict(
                        x=plan.vector,
                        gain=gain,
                        rate=float(100 * np.log(bits / state.anchor["bits"])),
                    )
                    imported += 1
        memory = archive[key]
        exploration = schedule(step, cfg["horizon"], cfg["exploration"])
        if step > 24 and not any(row["improved"] for row in history[-12:]):
            exploration = max(0.30, exploration)
        temperature = max(0.8, 1.5 - 0.7 * step / cfg["horizon"])
        features = torch.tensor([p.vector for p in plans])
        if collection_actor is None:
            logits = model(features)[0].detach()
        else:
            with torch.no_grad():
                logits = collection_actor(features).squeeze(-1)
        if cfg.get("focus", True) and step >= cfg["horizon"] // 2:
            best = max(memory, key=lambda i: min(memory[i]["gain"]))
            if best:
                src = np.asarray(plans[best].vector[5:8])
                focus = np.exp(
                    -np.linalg.norm(
                        np.asarray([p.vector[5:8] for p in plans]) - src, axis=1
                    )
                    * 8
                )
                logits = logits + 0.35 * torch.as_tensor(focus, dtype=logits.dtype)
        prob = (1 - exploration) * (logits / temperature).softmax(
            dim=0
        ) + exploration * explore_weights(plans)
        idx = int(torch.multinomial(prob, 1, generator=gen))
        before, hits = corpus.budget.used, corpus.hits
        row, gain, status = corpus.measure_plan(state, plans[idx])
        novel = idx not in memory and gain is not None
        if novel:
            memory[idx] = dict(
                x=plans[idx].vector,
                gain=gain,
                rate=float(100 * np.log(row["bits"] / state.anchor["bits"])),
            )
        ranked = sorted(k for k, v in archive.items() if len(v) > 1 and k != key)
        ordered = (
            ranked[step % len(ranked) :] + ranked[: step % len(ranked)]
            if ranked
            else []
        )
        measures = [
            (
                measured_losses(model, list(archive[k].values()), cfg["objective"])
                if loss_fn is None else loss_fn(model, list(archive[k].values()), cfg)
            )
            for k in [key, *ordered[:2]]
            if len(archive[k]) > 1
        ]
        grad = 0.0
        rank_value = pred_value = None
        lr = cfg["lr"] * (1.0 if step < 0.8 * cfg["horizon"] else 0.4)
        if measures:
            rank, pred = (torch.stack(x).mean() for x in zip(*measures))
            loss = rank + pred
            rank_value, pred_value = float(rank.detach()), float(pred.detach())
            if cfg["objective"] != "frozen":
                for group in opt.param_groups:
                    group["lr"] = lr
                opt.zero_grad(set_to_none=True)
                loss.backward()
                grad = float(
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), 2.0, error_if_nonfinite=True
                    )
                )
                opt.step()
        elapsed = time.perf_counter() - start
        time_sum += elapsed
        event = dict(
            **plans[idx].row(),
            episode=step // cfg["steps"] + 1,
            episode_step=step % cfg["steps"] + 1,
            step=step + 1,
            series=name,
            q=q,
            new_actual=corpus.budget.used - before,
            cache_hits=corpus.hits - hits,
            seconds=elapsed,
            elapsed=time_sum,
            lr=lr,
            probability=float(prob[idx]),
            epsilon=exploration,
            temperature=temperature,
            grad=grad,
            clip=int(grad > 2),
            entropy=float(-(prob * prob.log()).sum()),
            loss=(
                rank_value + pred_value
                if rank_value is not None and cfg["objective"] != "frozen"
                else None
            ),
            rank=rank_value,
            scorer=pred_value,
            pg=None,
            retain=None,
            reward=min(gain) if gain is not None else None,
            reward_status=status,
            compression_pct=100
            * (
                row["bits"] / next(r["bits"] for r in state.gt if r["voxel_size"] == q)
                - 1
            ),
            bits=row["bits"],
            d1=row["d1_psnr"],
            d2=row["d2_psnr"],
            candidate_mean=mean(min(x["gain"]) for x in memory.values()),
            candidate_best=max(min(x["gain"]) for x in memory.values()),
            improved=int(gain is not None and min(gain) > 0),
            novel=int(novel),
            novel_improved=int(novel and min(gain) > 0),
            imported_actual=imported,
            bank_size=len(plans),
        )
        history.append(event)
        save_checkpoint(root / "latest.pth")
        log(root, event)
        save_csv(root / "training.csv", history)
        if (step + 1) % cfg["steps"] == 0:
            save_checkpoint(root / f"episode_{event['episode']:04d}.pth")
            save_csv(
                root / "episodes.csv",
                episodes(history, cfg["steps"], extra_metrics=DISCOVERY_METRICS),
            )
            plot_training(root)
            probe(root, corpus, model, cfg, step + 1)
            plot_probe(root)
            validate_episode(step + 1)
