"""Route10の開始、再開、Actual評価、評価用推論。"""

import argparse
import math
from pathlib import Path
import os
import sys
import time

import torch

from experiments.route9.run import atomic_json
from experiments.route9_allseries.baseline import freeze
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import lock
from utils.bdrate.io import sha256

from .data import Corpus
from .evaluation import candidates, choose, choice_row, evaluate, export_inference
from .learning import Learner, OPTIMIZER_VERSION, task
from .monitor import episodes, log, new_run, plot, publish_logs, repair_log, save_csv
from .preview import Preview


def checkpoint(path, learner):
    tmp = path.with_suffix(".tmp")
    torch.save(learner.state_dict(), tmp)
    tmp.replace(path)


def training(a, root, corpus, preview, cfg, agent):
    total = a.episodes * cfg["steps"]
    old = agent.history
    if len(old) > total:
        raise ValueError("Episode上限が保存済み更新数未満")
    repair_log(root, old)
    save_csv(root / "training.csv", old)
    save_csv(root / "episodes.csv", episodes(old, cfg["steps"]))
    if old and len(old) % cfg["steps"] == 0:
        records = root / "validation_history.json"
        history = read_json(records) if records.exists() else []
        save_csv(root / "validation.csv", history)
        done = {v["step"] for v in history}
        if len(old) not in done:
            finish_episode(a, root, corpus, preview, cfg, agent)
        else:
            plot(root)
    elapsed = sum(x["seconds"] for x in old)
    for i in range(len(old), total):
        t = time.perf_counter()
        name, q = task(corpus.groups["train"], i, cfg["seed"], cfg["widths"])
        actual, hits = corpus.budget.used, corpus.hits
        # 研究分割の同じ候補を再評価できるseedを維持する。
        state = corpus.state(name, q, cfg["seed"])
        value = agent.update(corpus, preview, state, cfg)
        seconds = time.perf_counter() - t
        elapsed += seconds
        ep, step = divmod(i, cfg["steps"])
        event = dict(
            episode=ep + 1,
            total_episodes=a.episodes,
            episode_step=step + 1,
            steps_per_episode=cfg["steps"],
            step=i + 1,
            series=name,
            q=q,
            new_actual=corpus.budget.used - actual,
            cache_hits=corpus.hits - hits,
            seconds=seconds,
            elapsed=elapsed,
            eta_seconds=elapsed / (i + 1) * (total - i - 1),
            **value,
        )
        agent.history.append(event)
        checkpoint(root / "latest.pth", agent)
        log(root, event)
        save_csv(root / "training.csv", agent.history)
        if (step + 1) != cfg["steps"]:
            continue
        finish_episode(a, root, corpus, preview, cfg, agent)


def finish_episode(a, root, corpus, preview, cfg, agent):
    update = len(agent.history)
    episode = update // cfg["steps"]
    valid = list(corpus.groups["internal"])
    save_csv(root / "episodes.csv", episodes(agent.history, cfg["steps"]))
    episode_path = root / f"episode_{episode:04d}.pth"
    if not episode_path.exists():
        checkpoint(episode_path, agent)
    # Validationの完了を待たずに、そのEpisodeの訓練図を公開する。
    plot(root)
    if a.validate_every and episode % a.validate_every == 0:
        print(f"Route10 validation {update} start", flush=True)
        folder = root / "validation" / f"{update:06d}"
        folder.mkdir(parents=True, exist_ok=True)
        freeze(
            folder / "checkpoint.json", dict(step=update, sha256=sha256(episode_path))
        )
        result = evaluate(
            folder, corpus, preview, agent.actor, agent.scorer, valid, cfg["seed"]
        )
        records = root / "validation_history.json"
        history = read_json(records) if records.exists() else []
        score = result["strict_mean"]
        history = [x for x in history if x["step"] != update]
        history.append(
            dict(
                step=update,
                d1=score[0] if score else None,
                d2=score[1] if score else None,
                valid=len(result["valid_series"]),
                series=len(valid),
                adoptable=result["adoptable"],
            )
        )
        atomic_json(records, history)
        print(
            f"Route10 validation {update} done mean={score} valid={len(result['valid_series'])}/{len(valid)}",
            flush=True,
        )
        trial = root / "best_research.json"
        prior_trial = read_json(trial) if trial.exists() else None
        if score is not None and (
            prior_trial is None
            or (max(score), sum(score))
            < (max(prior_trial["score"]), sum(prior_trial["score"]))
        ):
            checkpoint(root / "best_research.pth", agent)
            atomic_json(
                trial,
                dict(step=update, score=score, eligible_series=result["valid_series"]),
            )

        save_csv(root / "validation.csv", history)
        prior = read_json(root / "best.json") if (root / "best.json").exists() else None
        if result["adoptable"] and (
            prior is None
            or all(x <= y for x, y in zip(score, prior["score"]))
            and any(x < y for x, y in zip(score, prior["score"]))
        ):
            checkpoint(root / "best.pth", agent)
            atomic_json(root / "best.json", dict(step=update, score=score))
        plot(root, validation_only=True)


def eval_names(corpus, group):
    if group in corpus.formal:
        return corpus.formal[group]
    if group == "allseries":
        return [
            name for name, r in corpus.records.items() if name == r["entry"]["sequence"]
        ]
    return list(corpus.groups[group])


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--unified-rd" in argv:
        from .unified_run import main as unified_main

        return unified_main([arg for arg in argv if arg != "--unified-rd"])
    if "--plan-policy" in argv:
        from .plan_run import main as plan_main

        return plan_main([arg for arg in argv if arg != "--plan-policy"])
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--mode", choices=("train", "evaluate", "infer", "plot"), default="train"
    )
    p.add_argument("--run-root", type=Path)
    p.add_argument(
        "--log-root", "--log_root", type=Path, default=Path("/data/maejima/log")
    )
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--steps-per-episode", type=int, default=16)
    p.add_argument(
        "--schedule-steps",
        type=int,
        help="探索日程の総更新数。新規runで省略すると episodes × steps-per-episode。",
    )
    p.add_argument("--validate-every", type=int)
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--lr", type=float, help="学習率。既定0.008、replayでは0.003。")
    p.add_argument(
        "--curriculum", choices=("legacy", "coverage", "spatial"), default="legacy"
    )
    p.add_argument(
        "--exploration", type=float, help="初期探索率。legacy 0.45、coverage/spatial 0.65。"
    )
    p.add_argument(
        "--objective", choices=("pg", "pairs", "hybrid", "replay"), default="hybrid"
    )
    p.add_argument("--budget", type=int, default=2600)
    p.add_argument("--rank-every", type=int, default=4)
    p.add_argument(
        "--train-widths",
        type=float,
        nargs="+",
        default=[1.75, 2.0, 2.25, 2.5, 3.0, 4.0],
    )
    p.add_argument("--cached-train", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--reuse-run", type=Path, action="append", default=[])
    p.add_argument("--series", nargs="+")
    p.add_argument(
        "--group",
        choices=("internal", "allseries", "fixed", "development"),
        default="internal",
    )
    p.add_argument("--width", type=float, default=3.0)
    p.add_argument("--ablation", action="store_true")
    p.add_argument("--retention-ablation", action="store_true")
    a = p.parse_args(argv)
    if a.schedule_steps is None:
        a.schedule_steps = a.episodes * a.steps_per_episode
    if a.exploration is None:
        a.exploration = 0.45 if a.curriculum == "legacy" else 0.65
    if a.lr is None:
        a.lr = 0.003 if a.objective == "replay" else 0.008
    if (
        min(a.episodes, a.steps_per_episode, a.schedule_steps) < 1
        or not 0 <= a.exploration <= 1
        or a.lr <= 0
    ):
        p.error("更新数と学習率は正値、探索率は0..1")
    if (
        not math.isfinite(a.lr)
        or not 0 <= a.seed < 2 ** 32
        or a.rank_every < 0
        or (a.validate_every is not None and a.validate_every < 0)
        or not set(a.train_widths) <= {1.75, 2.0, 2.25, 2.5, 3.0, 4.0}
    ):
        p.error("学習率・seed・評価間隔・訓練幅を確認してください")
    if a.run_root is None and (a.resume or a.mode != "train"):
        p.error("--run-root が必要")
    root = (a.run_root or new_run(a.log_root)).resolve()
    root.mkdir(parents=True, exist_ok=True)
    if a.mode == "plot":
        with lock(root):
            plot(root)
            if (root / "config.json").is_file():
                paths = publish_logs(root, a.log_root)
                print(f"Route10 log={paths['MyNetwork_train.txt']}", flush=True)
                print(f"Route10 episode_plot={paths['epi_loss.png']}", flush=True)
                print(f"Route10 total_loss_plot={paths['total_loss.png']}", flush=True)
        return
    cfg = dict(
        schema="route10-v2",
        steps=a.steps_per_episode,
        schedule_steps=a.schedule_steps,
        widths=a.train_widths,
        seed=a.seed,
        lr=a.lr,
        exploration=a.exploration,
        curriculum=a.curriculum,
        objective=a.objective,
        cached=a.cached_train,
        rank_every=a.rank_every,
        validate_every=5 if a.validate_every is None else a.validate_every,
    )
    saved = root / "config.json"
    if a.resume or a.mode != "train":
        if not saved.is_file() or read_json(saved).get("schema") != "route10-v2":
            p.error("Route10のrun-rootを指定してください")
    elif any(root.iterdir()):
        p.error("新規訓練には空のrun-rootを指定してください")

    os.environ.setdefault("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "6144")
    with lock(root):
        if a.mode == "train" and not a.resume and saved.exists():
            p.error("既存runには --resume が必要")
        if a.resume or a.mode != "train":
            if not saved.exists():
                p.error("保存済み設定なし")
            cfg = read_json(saved)
        else:
            freeze(saved, cfg)
        if a.validate_every is None:
            a.validate_every = cfg.get("validate_every", 5)
        latest = root / "latest.pth"
        initial_path = root / "initial.pth"
        path = latest
        if a.resume or a.mode != "train":
            path = a.checkpoint or (latest if latest.exists() else initial_path)
        print(f"Route10 logs={root} checkpoint={path}", flush=True)
        if a.mode == "train":
            (root / "MyNetwork_train.txt").touch(exist_ok=True)
            paths = publish_logs(root, a.log_root)
            print(f"Route10 log={paths['MyNetwork_train.txt']}", flush=True)
            print(f"Route10 episode_plot={paths['epi_loss.png']}", flush=True)
            print(f"Route10 total_loss_plot={paths['total_loss.png']}", flush=True)
        agent = Learner(cfg["seed"], cfg["lr"])
        if a.resume or a.mode != "train":
            state = torch.load(path, map_location="cpu")
            if a.resume and state.get("optimizer_version") != OPTIMIZER_VERSION:
                p.error("更新規約の旧版checkpointです。評価には使えます。再開には修正版を指定してください")
            agent.load_state_dict(state)
            if a.resume and a.checkpoint is not None and path != latest:
                p.error("同じrunへの再開は最新checkpointのみ")
        elif not initial_path.exists():
            checkpoint(initial_path, agent)
        reuse = tuple(path.resolve() for path in a.reuse_run)
        for prior in reuse:
            if (
                not (prior / "config.json").is_file()
                or read_json(prior / "config.json").get("schema") != cfg["schema"]
            ):
                p.error("--reuse-runには同じ版のRoute10出力を指定")
        # 凍結モデル構築中に消費する乱数はRoute10の保存状態へ持ち込まない。
        with torch.random.fork_rng(devices=[]):
            corpus = Corpus(root, a.budget, cfg["cached"], reuse=reuse)
        preview = Preview(root, reuse=reuse)
        try:
            if a.mode == "train":
                training(a, root, corpus, preview, cfg, agent)
            else:
                if a.output is None:
                    p.error("--output が必要")
                out = a.output.resolve()
                out.mkdir(parents=True, exist_ok=False)
                freeze(
                    out / "checkpoint.json",
                    dict(
                        path=str(path.resolve()),
                        sha256=sha256(path),
                        mode=a.mode,
                        group=a.group,
                        series=a.series,
                        width=a.width if a.mode == "infer" else None,
                    ),
                )
                if a.mode == "evaluate":
                    other = None
                    if a.ablation or a.retention_ablation:
                        initial = Learner(cfg["seed"], cfg["lr"])
                        initial.load_state_dict(
                            torch.load(root / "initial.pth", map_location="cpu")
                        )
                        other = initial.actor, initial.scorer
                    evaluate(
                        out,
                        corpus,
                        preview,
                        agent.actor,
                        agent.scorer,
                        a.series or eval_names(corpus, a.group),
                        cfg["seed"],
                        other,
                        retention=a.retention_ablation,
                    )
                elif not a.series or len(a.series) != 1:
                    p.error("inferには --series を1件指定")
                else:
                    with torch.no_grad():
                        state = corpus.state(a.series[0], a.width, cfg["seed"])
                        pick = choose(
                            candidates(corpus, preview, state, agent.actor),
                            agent.scorer,
                        )
                        result = choice_row(corpus, state, out, pick)
                        export_inference(out, result)
        finally:
            preview.close()
            corpus.close()
