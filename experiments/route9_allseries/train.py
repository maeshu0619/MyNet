"""現在のActorの提案をActual測定し、更新・保存・再開を行う。"""

import argparse
import csv
import math
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from experiments.route9_online.run import lock
from utils.bdrate.io import sha256

from .baseline import freeze, ROLE
from .measure import Experiment
from .policy import Policy, Scorer


def read_plans(run, name, q):
    candidates = read_json(run / "plans" / name / str(q) / "plans.json")[
        "plans"
    ].values()
    return [x for x in candidates if x["features"] is not None]


def bank(run, name, q, plans):
    result = {}
    for spec in plans:
        path = run / "actual" / name / str(q) / (spec["name"] + ".json")
        if path.is_file():
            measurement = read_json(path)
            if measurement["axes"] is not None:
                result[spec["name"]] = [-x for x in measurement["axes"]]
    return result


def update_pair(policy, plans, values, explore):
    known = [i for i, p in enumerate(plans) if p["name"] in values] + [len(plans)]
    targets = [min(values[plans[i]["name"]]) for i in known[:-1]] + [0.0]
    prob = policy(plans, explore).clamp_min(1e-12)
    log_p = prob[known].log()
    reward = torch.tensor(targets)
    a, b = torch.where(reward[:, None] > reward[None, :] + 1e-8)
    if len(a) == 0:
        return prob.sum() * 0
    return (
        F.softplus(log_p[b] - log_p[a]) * (reward[a] - reward[b]).clamp(max=4)
    ).mean()


def score_loss(scorer, plans, values):
    measured = [p for p in plans if p["name"] in values]
    if not measured:
        return None
    pred = scorer(measured)
    truth = torch.tensor([values[p["name"]] for p in measured])
    weight = torch.where(truth.min(dim=1).values > 0, 1.5, 1.0)
    return (F.smooth_l1_loss(pred, truth, reduction="none").mean(1) * weight).mean()


def save(path, state):
    dest = path.parent / (path.name + ".tmp")
    torch.save(state, dest)
    dest.replace(path)


def logs(run, event):
    with (run / "training.csv").open("a") as out:
        w = csv.DictWriter(out, fieldnames=list(event))
        if out.tell() == 0:
            w.writeheader()
        w.writerow(event)
    print("TRAIN", event, flush=True)


def train(a):
    torch.set_num_threads(2)
    torch.manual_seed(a.seed)
    generator = torch.Generator().manual_seed(a.seed)
    parent = a.run
    run = a.output
    run.mkdir(parents=True, exist_ok=True)
    roles = [name for name, role in ROLE.items() if role == "train"]
    states = [
        (name, q)
        for name in roles
        for q in (2.0, 2.25, 2.5, 3.0)
        if read_plans(parent, name, q)
    ]
    protocol = dict(
        seed=a.seed,
        objective=a.objective,
        lr=a.lr,
        exploration=a.exploration,
        states=[list(s) for s in states],
        source=str(parent.resolve()),
        plans=sha256(parent / "frozen_plans.json"),
        code={
            f: sha256(Path(__file__).with_name(f)) for f in ("policy.py", "train.py")
        },
    )
    if not states:
        raise ValueError("訓練候補が未準備")
    actor, scorer = Policy(), Scorer()
    opt, reg = (
        torch.optim.AdamW(actor.parameters(), lr=a.lr),
        torch.optim.AdamW(scorer.parameters(), lr=a.lr),
    )
    snapshot_path = run / "reference_bank.json"
    if snapshot_path.exists():
        initial_bank = read_json(snapshot_path)
    elif a.reference is not None:
        initial_bank = read_json(a.reference)
    else:
        initial_bank = {
            f"{name}/{q}": bank(parent, name, q, read_plans(parent, name, q))
            for name, q in states
        }
    freeze(snapshot_path, initial_bank)
    protocol["reference_bank"] = sha256(snapshot_path)
    freeze(run / "protocol.json", protocol)
    archive = {k: dict(v) for k, v in initial_bank.items()}
    visited = {k: set(v) for k, v in initial_bank.items()}
    start, history, wins, count = 0, [], {}, 0
    # 参照方策を構築してから保存済みRNGを復元する。
    reference = Policy().eval().requires_grad_(False)
    if (run / "last.pth").exists():
        if not a.resume:
            raise ValueError("既存runには --resume が必要")
        saved = torch.load(run / "last.pth", map_location="cpu")
        if saved["config"] != protocol:
            raise ValueError("再開条件が変更された")
        for module, key in (
            (actor, "actor"),
            (scorer, "scorer"),
            (opt, "optimizer"),
            (reg, "reg_optimizer"),
        ):
            module.load_state_dict(saved[key])
        start, history, count, wins = (
            saved["step"],
            saved["history"],
            saved["count"],
            saved["wins"],
        )
        archive = saved["archive"]
        visited = saved["visited"]
        torch.set_rng_state(saved["torch_rng"])
        generator.set_state(saved["generator"])
        with (run / "training.csv").open("w") as out:
            if history:
                w = csv.DictWriter(out, fieldnames=list(history[0]))
                w.writeheader()
                w.writerows(history)
    elif a.resume:
        raise FileNotFoundError(run / "last.pth")
    trial = Experiment(parent, a.budget, "train_" + run.name)
    try:
        for index in range(start, a.steps):
            t = time.perf_counter()
            name, q = states[index % len(states)]
            plans = read_plans(parent, name, q)
            memory = archive[f"{name}/{q}"]
            # 系列・幅ごとに実測が確認された後でのみ、同一条件で探索の幅を縮める。
            state = (name, q)
            base_e = max(0.1, a.exploration / (1.0 + 0.35 * wins.get(state, 0)))
            distribution = actor(plans, base_e)
            chosen = int(
                torch.multinomial(distribution.detach(), 1, generator=generator)
            )
            action = plans[chosen]["name"] if chosen < len(plans) else "Keep"
            state_key = f"{name}/{q}"
            fresh = action != "Keep" and action not in visited[state_key]
            if action != "Keep":
                visited[state_key].add(action)
            previous_charge = trial.budget.used
            gain = trial.evaluate(name, q, action)["axes"]
            score = None if gain is None else -max(gain)
            if action != "Keep" and gain is not None:
                memory[action] = [-v for v in gain]
                if score > 0 and fresh:
                    wins[state] = wins.get(state, 0) + 1
            ref = reference(plans).detach()
            current = actor(plans).clamp_min(1e-12)
            kl = (ref * (ref.clamp_min(1e-12).log() - current.log())).sum()
            if a.objective == "pairs":
                loss = update_pair(actor, plans, memory, base_e) + 0.15 * kl
            elif score is not None:
                # Keepを行動に依存しない基準として使用する。範囲外はPGラベルなし。
                loss = -score * distribution[chosen].clamp_min(1e-12).log() + 0.15 * kl
            else:
                loss = 0.15 * kl
            opt.zero_grad()
            loss.backward()
            g = float(
                torch.nn.utils.clip_grad_norm_(
                    actor.parameters(), 2.0, error_if_nonfinite=True
                )
            )
            opt.step()
            s = score_loss(scorer, plans, memory)
            h = 0.0
            if s is not None:
                reg.zero_grad()
                s.backward()
                h = float(
                    torch.nn.utils.clip_grad_norm_(
                        scorer.parameters(), 2.0, error_if_nonfinite=True
                    )
                )
                reg.step()
            count += fresh
            event = dict(
                step=index + 1,
                series=name,
                q=q,
                action=action,
                new=bool(fresh),
                measured=count,
                budget_used=trial.budget.used,
                reward=score,
                loss=float(loss.detach()),
                score_loss=None if s is None else float(s.detach()),
                actor_norm=g,
                scorer_norm=h,
                probability=float(distribution[chosen].detach()),
                exploration=base_e,
                bank=len(memory),
                actual_new=trial.budget.used - previous_charge,
                axes_d1=None if gain is None else gain[0],
                axes_d2=None if gain is None else gain[1],
                seconds=time.perf_counter() - t,
            )
            history.append(event)
            ckpt = dict(
                actor=actor.state_dict(),
                scorer=scorer.state_dict(),
                optimizer=opt.state_dict(),
                reg_optimizer=reg.state_dict(),
                generator=generator.get_state(),
                torch_rng=torch.get_rng_state(),
                config=protocol,
                step=index + 1,
                history=history,
                count=count,
                wins=wins,
                archive=archive,
                visited=visited,
            )
            save(run / "last.pth", ckpt)
            if (index + 1) % a.save_every == 0 or index + 1 == a.steps:
                save(run / f"{index+1:06d}.pth", ckpt)
            logs(run, event)
    finally:
        trial.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=8)
    p.add_argument("--budget", type=int, default=16)
    p.add_argument("--seed", type=int, default=247)
    p.add_argument("--lr", type=float, default=0.025)
    p.add_argument("--exploration", type=float, default=0.4)
    p.add_argument("--objective", choices=("pg", "pairs"), default="pg")
    p.add_argument("--save-every", type=int, default=8)
    p.add_argument("--reference", type=Path)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if (
        a.steps < 1
        or a.save_every < 1
        or not 0 <= a.exploration <= 1
        or not math.isfinite(a.lr)
        or a.lr <= 0
    ):
        p.error("steps/save-everyは正値、explorationは0から1、lrは有限正値")
    a.output.mkdir(parents=True, exist_ok=True)
    with lock(a.output):
        train(a)


if __name__ == "__main__":
    main()
