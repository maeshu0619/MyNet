"""確定レートと直接SRの被覆で、未計測の移送候補を2件ずつ診断する。"""

import argparse
import fcntl
from pathlib import Path
import time

import numpy as np
from scipy.spatial import cKDTree

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_joint.common import read_json
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_online.run import lock
from experiments.route9_rd_explore.run import get_grid
from utils.bdrate.io import sha256, write_geometry

from .baseline import ROLE, freeze
from .measure import Experiment
from .preview import rates


WIDTH = 3.0
RISK_WEIGHT = 0.5


def proposals(meta):
    covered = set(meta["screen"]) | {meta["rule"]}
    plans = [
        v
        for k, v in meta["plans"].items()
        if k not in covered and v["features"] is not None and v["amount"] <= 4
    ]
    out = []
    for family in ("merge", "restore"):
        choices = [r for r in plans if r["family"] == family]
        if choices:
            out.append(
                min(
                    choices,
                    key=lambda r: r["features"][-2]
                    - 0.12 * r["features"][10] / max(1, r["amount"]),
                )
            )
    return out


class CloudProxy:
    def __init__(self, reference, q):
        self.x = reference
        self.tree = cKDTree(reference)
        self.q = q

    def __call__(self, reconstruction):
        forward = np.square(cKDTree(reconstruction).query(self.x, workers=2)[0])
        reverse = np.square(self.tree.query(reconstruction, workers=2)[0])
        # 閾値選択にGTを含めない。原点・スケールを合わせた保持X0を参照する。
        return np.array(
            [
                forward.mean(),
                reverse.mean(),
                np.maximum(forward - self.q ** 2, 0.0).mean(),
            ]
        )


def prepare(run, root, states):
    tasks = {}
    for name, q in states:
        meta = read_json(run / "plans" / name / str(q) / "plans.json")
        for spec in proposals(meta):
            ref = Path(spec["file"])
            if sha256(ref) != spec["file_sha256"]:
                raise ValueError(ref)
            save = root / name / str(q) / spec["name"]
            save.mkdir(parents=True, exist_ok=True)
            grid = save / "candidate.ply"
            if not grid.exists():
                write_geometry(grid, np.load(ref))
            tasks[f"{name}/{q}/{spec['name']}"] = dict(
                grid=str(grid), order=str(save / "ordered.npy")
            )
    return tasks


def discover(run, root, worker, tasks, exact, states, reused):
    out = list(reused)
    for name, q in states:
        folder = root / name / str(q)
        folder.mkdir(parents=True, exist_ok=True)
        base = read_json(run / "baselines" / name / str(q) / "baseline.json")["anchor"]
        meta = read_json(run / "plans" / name / str(q) / "plans.json")
        options = proposals(meta)
        if not options:
            out.append(dict(series=name, q=q, choice="Keep", proposals=[]))
            continue
        proxy = CloudProxy(get_grid(base) * q, q)
        before = proxy(decoded(base))
        audits = []
        for spec in options:
            save = folder / spec["name"]
            key = f"{name}/{q}/{spec['name']}"
            rate = exact[key]
            low = tasks[key]["order"]
            sig = signature(base)
            xyz, timing = sr(
                worker, save / "direct", str(low), sig["counts"], sig["origin"], q
            )
            quality = proxy(xyz)
            rate_term = 100 * np.log(rate["predicted_bits"] / base["bits"])
            risk_term = 100 * np.log((quality + q ** 2) / (before + q ** 2))
            score = float(rate_term + RISK_WEIGHT * max(risk_term))
            audits.append(
                dict(
                    mode=spec["name"],
                    bits=rate["predicted_bits"],
                    before=before.tolist(),
                    after=quality.tolist(),
                    sr_path=timing["decoded_path"],
                    cpu_seconds=rate["cpu_seconds"],
                    sr_seconds=timing["seconds"],
                    risk=risk_term.tolist(),
                    delta_rate=float(rate_term),
                    proxy_score=score,
                )
            )
        best = min(audits, key=lambda c: c["proxy_score"]) if audits else None
        choice = (
            best["mode"] if best is not None and best["proxy_score"] < 0 else "Keep"
        )
        out.append(dict(series=name, q=q, choice=choice, proposals=audits))
        print("PREVIEW_SEARCH", name, choice, len(audits), flush=True)
    freeze(root / "frozen.json", out)


def measured(run, root, budget, extended):
    rows = read_json(root / "frozen.json")
    env = Experiment(run, budget, root.name)
    full = {}
    try:
        for r in rows:
            choice = next((c for c in r["proposals"] if c["mode"] == r["choice"]), None)
            todo = (
                r["proposals"] if not extended else ([] if choice is None else [choice])
            )
            for c in todo:
                v = env.evaluate(r["series"], r["q"], c["mode"])
                proposed = np.unique(
                    decoded({"actual": {"decoded_path": c["sr_path"]}}) * r["q"], axis=0
                )
                if v["row"]["bits"] != c["bits"] or not np.array_equal(
                    proposed, decoded(v["row"])
                ):
                    raise ValueError("確定長・直接SRと新規Actualが不一致")
                c["actual_axes"] = v["axes"]
                c["x0_cost"] = v["cost"]
            if extended:
                group = full.setdefault(r["series"], {})
                baseline = env.base(r["series"], r["q"])
                selected = (
                    baseline["anchor"]
                    if choice is None
                    else read_json(
                        run
                        / "actual"
                        / r["series"]
                        / str(r["q"])
                        / (r["choice"] + ".json")
                    )["row"]
                )
                group[r["q"]] = (baseline["native"], baseline["anchor"], selected)
    finally:
        env.close()
    atomic_json(root / "results.json", rows)
    if extended:
        table = {}
        for name, group in full.items():
            gt, base, selected = zip(*(group[q] for q in sorted(group)))
            if len(gt) != 9:
                raise ValueError(f"全9点がありません: {name}")
            table[name] = dict(baseline=curves(gt, base), preview=curves(gt, selected))
        atomic_json(root / "summary.json", table)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--stage", choices=("preview", "actual"), required=True)
    p.add_argument("--budget", type=int, default=18)
    p.add_argument("--extend-internal", action="store_true")
    a = p.parse_args()
    root = a.run / ("new_preview_internal" if a.extend_internal else "new_preview")
    root.mkdir(exist_ok=True)
    with lock(root):
        if a.stage == "actual":
            measured(a.run, root, a.budget, a.extend_internal)
            return
        if (root / "frozen.json").exists():
            return
        records = read_json(a.run / "cohort.json")["records"]
        reused = []
        if a.extend_internal:
            roster = [n for n in records if ROLE[n] == "internal"]
            reused = [
                r
                for r in read_json(a.run / "new_preview/frozen.json")
                if r["series"] in roster
            ]
            states = [
                (n, q)
                for n in roster
                for q in records[n]["entry"]["voxels"]
                if q != WIDTH
            ]
        else:
            states = [(n, WIDTH) for n in records]
        tasks = prepare(a.run, root, states)
        exact = rates(root, tasks)
        with (LOG / "route9_gpu_worker.lock").open("a") as mutex:
            fcntl.flock(mutex, fcntl.LOCK_EX)
            worker = SRDiagnosticCodec(root / f"worker_{time.time_ns()}")
            try:
                discover(a.run, root, worker, tasks, exact, states, reused)
            finally:
                worker.close()


if __name__ == "__main__":
    main()
