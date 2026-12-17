"""Actualキャッシュで候補被覆、レート、品質予測の寄与を分解する。"""

import argparse
from collections import defaultdict
from itertools import product
from pathlib import Path

import numpy as np

from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_domain_audit.summarize import strictly_valid
from experiments.route9_joint.common import read_json
from experiments.route9_rd_explore.proxy_audit import ProxySurface
from experiments.route9_rd_explore.run import DOMAIN, get_grid

from .rate import cached, physical
from .run import MODES, OLD

CONTROLS = {"legal": "random", "sibling": "joint"}
CORE = (*CONTROLS, *MODES)


def path_cases(root):
    return sorted({p.parent for p in root.glob("cases/*/*/case.json")})


def bank(folder):
    c = read_json(folder / "case.json")
    old = Path(c["archive"])
    groups = {k: read_json(old / (v + ".json")) for k, v in CONTROLS.items()}
    for file in folder.glob("*.json"):
        if file.stem in (
            "case",
            "primary_modes",
            "secondary_modes",
            "distributed_modes",
        ):
            continue
        v = read_json(file)
        if "row" in v:
            groups[file.stem] = v
    return c, groups


def rate_plan(root):
    req = {}
    old = []
    for folder in path_cases(root):
        c, rows = bank(folder)
        # 無編集との絶対比較に必要な基準も再計算する。
        for mode, row in [("anchor", c["anchor"])] + [
            (k, v["row"]) for k, v in rows.items()
        ]:
            item = req.setdefault(
                row["grid"], dict(case=str(folder), mode=mode, row=row)
            )
            if c["q"] == 3.0 and (c["entry"]["sequence"], mode) in (
                ("loot", "parent_drop"),
                ("phil", "parent_drop"),
                ("BlueSquat", "repair"),
                ("ElegantDance", "repair"),
            ):
                item["save_order"] = str(folder / f"ordered_{mode}.npy")
    for name in ("collapse", "holdout"):
        for p in (OLD / name / "cases").glob("*/*/baseline.json"):
            old.append(read_json(p)["anchor"])
            old.extend(
                read_json(q)["row"]
                for q in p.parent.glob("*.json")
                if q.stem in ("random", "coverage", "joint")
            )
    old.extend(x["row"] for x in req.values())
    unique = {r["actual"]["streams"][0]: r for r in old}
    import time

    started = time.perf_counter()
    for source, row in unique.items():
        stages, _ = physical(source)
        if cached(row) != stages[0]:
            raise ValueError("保存済みCDFからの長さ予測が不一致")
    atomic_json(
        root / "cached_rate.json",
        dict(
            streams=len(unique), all_exact=True, seconds=time.perf_counter() - started
        ),
    )
    atomic_json(root / "rate_plan.json", list(req.values()))


def scorecard(rows, chosen, oracle):
    def gain(r):
        return 0.0 if r is None else max(r["axes"])

    return dict(
        conditions=len(rows),
        coverage=sum(v < 0 for v in oracle),
        adopted=sum(r is not None for r in chosen),
        success=sum(gain(r) < 0 for r in chosen),
        false_accept=sum(gain(r) > 0 for r in chosen),
        missed=sum(gain(r) >= 0 and best < 0 for r, best in zip(chosen, oracle)),
        mean_regret=float(np.mean([gain(r) - best for r, best in zip(chosen, oracle)])),
        mean_axes=np.mean(
            [r["axes"] if r else [0.0, 0.0] for r in chosen], axis=0
        ).tolist(),
        modes=[r["mode"] if r else "Keep" for r in chosen],
    )


def quality(rows):
    usable = [r for r in rows if r["axes"] is not None]
    train = [r for r in usable if r["role"] == "fit"]
    x = np.array([r["proxy_db"] for r in train])
    y = np.array([r["q_actual"] for r in train])
    slope = np.minimum(0, (x * y).sum(axis=0) / np.maximum((x * x).sum(axis=0), 1e-9))
    for r in usable:
        r["q_predict"] = (np.asarray(r["proxy_db"]) * slope).tolist()
    by = defaultdict(list)
    cal = [r for r in usable if r["role"] == "calibration"]
    risk = np.maximum(
        0,
        np.quantile(
            [np.asarray(r["q_actual"]) - r["q_predict"] for r in cal], 0.8, axis=0
        ),
    )
    for r in usable:
        if r["role"] == "internal":
            by[r["case"]].append(r)
    blocks = list(by.values())
    oracle = [min([0.0] + [max(r["axes"]) for r in v]) for v in blocks]
    choices = {}

    def pick(block, rate, q, margin, slots=4):
        # 安価な2枠対照はレートだけで事前に絞り、その後に品質を読む。
        options = sorted(block, key=lambda r: r[rate])[:slots]
        c = min(options, key=lambda r: max(r[rate] + np.asarray(r[q]) + margin))
        return c if max(c[rate] + np.asarray(c[q]) + margin) < 0 else None

    for k, rt, q, offset, slots in (
        ("nll_pred", "nll", "q_predict", 0.0, len(CORE)),
        ("length_pred", "length", "q_predict", 0.0, len(CORE)),
        ("nll_actual_quality", "nll", "q_actual", 0.0, len(CORE)),
        ("actual_oracle", "length", "q_actual", 0.0, len(CORE)),
        ("length_calibrated", "length", "q_predict", risk, len(CORE)),
        ("length_top2", "length", "q_predict", 0.0, 2),
        ("top2_oracle", "length", "q_actual", 0.0, 2),
    ):
        choices[k] = scorecard(
            blocks, [pick(b, rt, q, offset, slots) for b in blocks], oracle
        )
    return dict(
        slope=slope.tolist(), offset=risk.tolist(), states=list(by), scores=choices
    )


def ceiling(root):
    output = []
    grouped = defaultdict(dict)
    for path in path_cases(root):
        c, options = bank(path)
        if c["entry"]["sequence"] == "BlueSquat":
            continue
        grouped[c["frame"]][c["q"]] = (c, options)
    for frame, cases in grouped.items():
        case = next(iter(cases.values()))[0]
        entry = case["entry"]
        xs, gt, orig = [], [], []
        for q in entry["voxels"]:
            if entry["dataset"] == "8i":
                path = root / "anchors_8i" / frame / str(q) / "baseline.json"
                if not path.is_file():
                    break
                r = read_json(path)
                a = dict(final=r["anchor"], gt=r["native"])
            else:
                path = DOMAIN / entry["dataset"] / frame / str(q) / "anchor.json"
                if not path.is_file():
                    break
                a = read_json(path)
            gt.append(a["gt"])
            orig.append(a["final"])
            found = cases.get(q)
            values = [("Keep", a["final"])]
            if found:
                reference, bank_ = found
                if (
                    a["final"]["bits"] != reference["anchor"]["bits"]
                    or a["final"]["grid"] != reference["anchor"]["grid"]
                ):
                    raise ValueError("9点差し替えの基準が一致しない")
                values.extend(
                    (k, v["row"]) for k, v in bank_.items() if v["axes"] is not None
                )
            xs.append(values)
        if len(xs) != 9:
            continue
        baseline = curves(gt, orig)
        b = np.array([baseline[m]["akima"]["bd_rate_percent"] for m in ("d1", "d2")])
        trials = {}
        for label, allowed in (
            ("saved_controls", {"Keep", *CONTROLS}),
            ("matched", {"Keep", *CORE}),
            ("all_measured", None),
        ):
            options = [
                [kv for kv in rows if allowed is None or kv[0] in allowed]
                for rows in xs
            ]
            best = None
            tried = 0
            for combination in product(*options):
                metrics = curves(gt, [r for _, r in combination])
                sides = [metrics[m]["akima"] for m in ("d1", "d2")]
                if not all(strictly_valid(r) for r in sides):
                    continue
                d = np.array([r["bd_rate_percent"] for r in sides])
                tried += 1
                if (d <= b + 1e-10).all() and (
                    best is None or (max(d), sum(d)) < best[0]
                ):
                    best = (
                        (max(d), sum(d)),
                        dict(
                            curves=metrics,
                            modes=[n for n, _ in combination],
                            akima=d.tolist(),
                        ),
                    )
            trials[label] = dict(
                valid_combinations=tried, oracle=best[1] if best else None
            )
        output.append(dict(series=entry["sequence"], baseline=baseline, trials=trials))
    return output


def analyze(root):
    rate = read_json(root / "rate_actual.json")
    lookup = {r["grid"]: r for r in rate}
    rows = []
    secondary = []
    for folder in path_cases(root):
        c, plans = bank(folder)
        anchor = c["anchor"]
        shadow = ProxySurface(get_grid(c["root"]) * c["q"])
        baseline = shadow.errors(decoded(anchor)).reshape(2, 2).max(axis=1)
        before = lookup[anchor["grid"]]
        for mode, v in plans.items():
            row = v["row"]
            r = lookup[row["grid"]]
            bits = 100 * np.log(row["bits"] / anchor["bits"])
            if mode in CORE:
                after = shadow.errors(decoded(row)).reshape(2, 2).max(axis=1)
                q_actual = (
                    np.asarray(v["axes"]) - bits if v["axes"] is not None else None
                )
                rows.append(
                    dict(
                        case=f'{c["entry"]["sequence"]}/{c["q"]}',
                        mode=mode,
                        role=c["role"],
                        axes=v["axes"],
                        bit_delta=row["bits"] - anchor["bits"],
                        nll_delta=r["nll"] - before["nll"],
                        nll=100 * np.log1p((r["nll"] - before["nll"]) / anchor["bits"]),
                        length=100
                        * np.log(r["predicted_bits"] / before["predicted_bits"]),
                        q_actual=q_actual.tolist() if q_actual is not None else None,
                        proxy_db=(
                            10
                            * np.log10(
                                np.maximum(baseline, 1e-12) / np.maximum(after, 1e-12)
                            )
                        ).tolist(),
                        cost=v.get("cost", c["cost"]),
                        gpu_mib=row["actual"]["peak_GPU_MiB"],
                        observed_seconds=row["seconds"],
                        native_sopa=row["actual"]["timing"]["SOPA_encode"],
                    )
                )
            else:
                secondary.append(
                    dict(
                        case=f'{c["entry"]["sequence"]}/{c["q"]}',
                        mode=mode,
                        axes=v["axes"],
                        bit_delta=row["bits"] - anchor["bits"],
                        cost=v["cost"],
                        q_db=[
                            row[m + "_psnr"] - anchor[m + "_psnr"] for m in ("d1", "d2")
                        ],
                        geometry=v["geometry"],
                        count_cost=v.get("count_relative", {}).get("x0"),
                        nll_delta=r["nll"] - before["nll"],
                        seconds=row["seconds"],
                    )
                )
    atomic_json(
        root / "analysis.json",
        dict(
            rows=rows,
            secondary=secondary,
            ablation=quality(rows),
            ceiling=ceiling(root),
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    (rate_plan if a.plan else analyze)(a.run)


if __name__ == "__main__":
    main()
