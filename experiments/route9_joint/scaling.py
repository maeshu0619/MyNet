"""Original GTから実効量子化幅を選ぶ。倍率は既存sideのvoxel欄で伝達する。"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.functional import smooth_l1_loss

from experiments.native_rd_search.pilot import header
from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_environment import FastEnvironment
from experiments.route9.run import atomic_json
from utils.bdrate.io import read_vertices, save_json, sha256
from .common import INITIAL, REFERENCE, SOURCE, initialize, read_json, worker_for
from .run import log_rate


ALPHAS = (1.0, 0.97, 1.03)


class ScalePolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.predict = nn.Sequential(nn.Linear(16, 24), nn.Tanh(), nn.Linear(24, 2))
        nn.init.zeros_(self.predict[-1].weight)
        nn.init.zeros_(self.predict[-1].bias)

    def scores(self, x):
        return torch.cat((x.new_zeros(1), -self.predict(x[1:]).amax(1)))


def geom_stats(grid, original, origin, width):
    residual = (original - origin) / width
    residual -= np.rint(residual)
    return np.array(
        [
            np.log(len(grid)),
            np.log(len(unique_rows(grid // 2))),
            np.log(len(unique_rows(grid // 4))),
            *np.square(residual).mean(axis=0),
            np.mean(np.abs(residual) > 0.45),
        ]
    )


class ScaledInputs:
    def __init__(self, env, voxel):
        self.env, self.nominal = env, voxel
        original, _ = read_vertices(env.frame.ref.folder / "GT.ply")
        origin = np.asarray(env.entry["origin"])
        valid = env.entry["voxels"]
        # 基準曲線の両端の量子化条件は固定する。
        self.alphas = [
            a
            for a in ALPHAS
            if a == 1.0
            or (
                min(valid) < voxel < max(valid)
                and min(valid) <= a * voxel <= max(valid)
            )
        ]
        self.grids = []
        self.stats = []
        # 符号化前に利用できる格子統計だけをScorerへ渡す。
        for a in self.alphas:
            width = a * voxel
            grid = env.frame.ref.grid(original, width)
            self.grids.append(grid)
            self.stats.append(geom_stats(grid, original, origin, width))
        base = self.stats[0]
        spacing = env.entry["nearest_median"]
        self.features = torch.tensor(
            np.asarray(
                [
                    np.r_[
                        a - 1.0,
                        np.log(voxel / spacing),
                        base[:3] / 15,
                        base[3:],
                        s - base,
                    ]
                    for a, s in zip(self.alphas, self.stats)
                ]
            ),
            dtype=torch.float32,
        )

    def encode(self, index):
        env = self.env
        old = env.v
        env.v = self.nominal * self.alphas[index]
        try:
            row = env.encode(self.grids[index])
            side = header(row["actual"]["streams"][1])
            if side["voxel"] != env.v or side["counts"] != [row["n0"], row["n1"]]:
                raise ValueError("sideの実効量子化幅・保存点数が不一致")
            return row
        finally:
            env.v = old


def replay_pilot(root, protocol):
    path = root.parent / "diagnosis" / "summary.json"
    records = {r["entry"]["id"]: r for r in protocol["train"]}
    contract = read_json(SOURCE / "native_contract.json")["contract"]
    from types import SimpleNamespace

    bank = []
    for case in read_json(path):
        record = records[case["frame"]]
        env = FastEnvironment(
            root / "pilot" / case["frame"], record, SimpleNamespace(contract=contract)
        )
        try:
            inputs = ScaledInputs(env, case["voxel"])
            for item in case["scale"]:
                delta = item["delta"]
                if item["alpha"] == 1.0 or None in delta.values():
                    continue
                if item["row"]["native_contract"] != contract:
                    raise ValueError("Scaling教師のNative契約が不一致")
                i = inputs.alphas.index(item["alpha"])
                label = [100 * np.log1p(delta[m] / 100) for m in ("d1", "d2")]
                bank.append((inputs.features[i].tolist(), label))
        finally:
            env.close()
    return bank


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--updates", type=int, default=16)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--min-scale-voxel", type=float, default=0.0)
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    _, _, protocol = initialize()
    torch.manual_seed(938)
    model = ScalePolicy()
    opt = torch.optim.AdamW(model.parameters(), lr=0.008, weight_decay=0.01)
    checkpoint = root / "checkpoint.pth"
    settings = dict(
        alphas=ALPHAS, seed=938, pilot=args.pilot, reference_sha256=sha256(INITIAL)
    )
    if (root / "settings.json").exists():
        if read_json(root / "settings.json") != dict(settings, alphas=list(ALPHAS)):
            raise ValueError("Scalingの再開には同一設定が必要です")
    else:
        save_json(root / "settings.json", settings)
    bank = (
        replay_pilot(root, protocol) if args.pilot and not checkpoint.exists() else []
    )
    completed = 0
    if checkpoint.exists():
        p = torch.load(checkpoint, map_location="cpu")
        model.load_state_dict(p["model"])
        opt.load_state_dict(p["optimizer"])
        torch.set_rng_state(p["torch_rng"])
        bank = p["bank"]
        completed = p["step"]
    worker = None
    envs = {}
    try:
        for step in range(completed, args.updates):
            record = protocol["train"][step % 4]
            q = (1.5, 2.0, 3.0, 2.5)[(step + step // 4) % 4]
            key = record["entry"]["id"]
            if not args.pilot and worker is None:
                worker = worker_for(root / f"native_{time.time_ns()}")
            traces = []
            calls = 0
            start = time.perf_counter()
            if not args.pilot:
                traces, calls = measure_scaling(
                    root, record, q, worker, envs, model, bank
                )
            norm = 0.0
            loss = None
            if bank:
                x, y = (torch.tensor(v, dtype=torch.float32) for v in zip(*bank))
                for _ in range(4):
                    opt.zero_grad()
                    loss = smooth_l1_loss(model.predict(x), y, beta=0.5)
                    loss.backward()
                    norm = float(
                        torch.nn.utils.clip_grad_norm_(
                            model.parameters(), 2.0, error_if_nonfinite=True
                        )
                    )
                    opt.step()
            atomic_json(
                root / f"update_{step+1:04d}.json",
                dict(
                    frame=None if args.pilot else key,
                    voxel=None if args.pilot else q,
                    traces=traces,
                    gradient_l2=norm,
                    label_count=len(bank),
                    loss=float(loss.detach()) if loss is not None else None,
                    new_Actual=calls,
                    seconds=time.perf_counter() - start,
                ),
            )
            tmp = checkpoint.with_suffix(".tmp")
            torch.save(
                dict(
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    bank=bank,
                    step=step + 1,
                    torch_rng=torch.get_rng_state(),
                    alphas=ALPHAS,
                    seed=938,
                    reference_sha256=sha256(INITIAL),
                ),
                tmp,
            )
            tmp.replace(checkpoint)
            print("scale update", step + 1, len(bank), norm, flush=True)
        if args.train_only:
            return
        if worker is None:
            worker = worker_for(root / f"native_{time.time_ns()}")
        suffix = (
            "" if args.min_scale_voxel == 0.0 else f"_scale_from_{args.min_scale_voxel}"
        )
        validation = root / f"validation_{args.updates:04d}{suffix}"
        cases = []
        for record in protocol["validation"]:
            key = record["entry"]["id"]
            folder = validation / key
            folder.mkdir(parents=True, exist_ok=True)
            env = FastEnvironment(folder, record, worker)
            points = []
            try:
                for q in record["entry"]["voxels"]:
                    path = folder / f"point_{q}.json"
                    env.prepare(q)
                    if path.exists():
                        row = read_json(path)
                        if row["checkpoint_sha256"] != sha256(checkpoint):
                            raise ValueError("評価再開時のcheckpoint不一致")
                    else:
                        if q < args.min_scale_voxel:
                            alpha, point, scores = 1.0, env.current, [0.0]
                        else:
                            inputs = ScaledInputs(env, q)
                            with torch.no_grad():
                                estimate = model.scores(inputs.features)
                            i = int(estimate.argmax())
                            alpha, point, scores = (
                                inputs.alphas[i],
                                inputs.encode(i),
                                estimate.tolist(),
                            )
                        row = dict(
                            nominal=q,
                            alpha=alpha,
                            point=point,
                            scores=scores,
                            checkpoint_sha256=sha256(checkpoint),
                        )
                        save_json(path, row)
                    points.append(row)
                    print("scale validation", key, q, row["alpha"], flush=True)
                comparison = dict(
                    BD={
                        "Network": curves(env.frame.base, [r["point"] for r in points]),
                        "Root_only": curves(env.frame.base, env.frame.base),
                    },
                    baseline=env.frame.base,
                    entry=record["entry"],
                    points=points,
                    new_Actual=env.actual_calls,
                )
                atomic_json(folder / "completed.json", comparison)
                cases.append(comparison)
            finally:
                env.close()
        summary = aggregate(cases)
        score = vector(summary)
        reference = read_json(REFERENCE)["score"]
        result = dict(
            summary=summary,
            score=score,
            reference=reference,
            checkpoint_sha256=sha256(checkpoint),
            min_scale_voxel=args.min_scale_voxel,
            validation_Actual=sum(case["new_Actual"] for case in cases),
            adoption_eligible=score is not None
            and all(score[k] <= reference[k] for k in reference),
            test_used=False,
        )
        atomic_json(validation / "summary.json", result)
        print(result, flush=True)
    finally:
        for env in envs.values():
            env.close()
        if worker is not None:
            worker.close()


def measure_scaling(root, record, q, worker, envs, model, bank):
    key = record["entry"]["id"]
    if key not in envs:
        envs[key] = FastEnvironment(root / "train" / key, record, worker)
    env = envs[key]
    calls = env.actual_calls
    env.prepare(q)
    anchor = log_rate(env.frame.base, env.current)
    inputs = ScaledInputs(env, q)
    with torch.no_grad():
        scores = model.scores(inputs.features)
    traces = []
    # 訓練では有効な2倍率を測り、推論は予測した1倍率だけを符号化する。
    for i in range(1, len(inputs.alphas)):
        row = inputs.encode(i)
        cost = log_rate(env.frame.base, row)
        target = (
            (cost - anchor).tolist()
            if anchor is not None and cost is not None
            else None
        )
        traces.append(
            dict(
                alpha=inputs.alphas[i],
                row=row,
                delta_log_rate=target,
                score=float(scores[i]),
            )
        )
        if target is not None:
            bank.append((inputs.features[i].tolist(), target))
    return traces, env.actual_calls - calls


if __name__ == "__main__":
    main()
