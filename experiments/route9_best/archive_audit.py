"""保存済み実測で上限と合法編集の採択規則を診断する。"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path


from experiments.route8.rd import curves
from experiments.route8.selfplay_stable.experiment import aggregate, vector
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_precision.evaluate import normalize
from experiments.route9_precision.plan import DEVELOPMENT_FRAMES
from experiments.route9_precision.study import compare

from .release import LOG, EVIDENCE

MATRIX = LOG / "route9_attribution_20261213" / "matrix"
RANKPAIR = LOG / "route9_rankpair_20261214"
RETENTION = LOG / "route9_retention_20261214"


def same_contract(candidate, incumbent):
    return all(
        candidate.get(k) == incumbent.get(k)
        for k in ("native_contract", "quality_contract")
    )


def archived(root, group, frame, q):
    path = root / group / frame / f"q_{q}.json"
    if path.is_file():
        yield read_json(path)["final"]


def oracle():
    protocol = read_json(RETENTION / "protected_originals/protected/protocol.json")
    groups = dict(
        fixed=protocol["validation"],
        development=[protocol["train"][i] for i in DEVELOPMENT_FRAMES],
    )
    saved = (
        RETENTION / "paired/validation/b6d6952bac8273db",
        RANKPAIR / "formal_pair911_calibrated/validation/3ff383afe51a3715",
        RANKPAIR / "formal_scorer911_calibrated/validation/41bc8f0fb7cc5582",
    )
    result = {}
    for group, records in groups.items():
        coverage = Counter()
        choices = {"physical": [], "equal_quality": []}
        improvements = []
        for record in records:
            frame = record["entry"]["id"]
            base = baseline_rows(record)
            final = {k: [] for k in choices}
            roots = []
            for q in record["entry"]["voxels"]:
                anchor = read_json(EVIDENCE / group / frame / f"q_{q}.json")
                start = anchor["final"]
                roots.append(anchor["root"])
                path = MATRIX / group / frame / f"q_{q}.json"
                data = read_json(path)
                bank = [v["final"] for v in data["selections"].values()]
                bank.extend(v["final"] for v in data.get("measured", {}).values())
                for root in saved:
                    bank.extend(archived(root, group, frame, q))
                unique = {
                    (r["bits"], r["d1_psnr"], r["d2_psnr"]): r
                    for r in bank
                    if same_contract(r, start)
                }
                old = start["bits"], start["d1_psnr"], start["d2_psnr"]
                unique.pop(old, None)
                coverage["points"] += 1
                coverage["alternative_points"] += bool(unique)
                coverage["alternatives"] += len(unique)
                scored = {name: [(0.0, start)] for name in final}
                for (bits, d1, d2), candidate in unique.items():
                    axes = compare(base, start, candidate)
                    if axes is None or max(axes) >= 0:
                        continue
                    scored["equal_quality"].append((max(axes), candidate))
                    if bits <= old[0] and d1 >= old[1] and d2 >= old[2]:
                        scored["physical"].append((max(axes), candidate))
                for name, scores in scored.items():
                    rank, chosen = min(scores, key=lambda s: s[0])
                    final[name].append(chosen)
                    if rank < 0:
                        coverage[name] += 1
                        improvements.append(
                            dict(
                                frame=frame,
                                q=q,
                                method=name,
                                worst_log_rate=rank,
                                bits=chosen["bits"],
                                old_bits=old[0],
                            )
                        )
            for name in choices:
                choices[name].append(
                    dict(
                        frame=frame,
                        BD=dict(
                            Network=curves(base, final[name]),
                            Root_only=curves(base, roots),
                        ),
                    )
                )
        metrics = {}
        for name, frames in choices.items():
            summaries = aggregate(frames)
            metrics[name] = dict(
                akima=vector(summaries),
                pchip=normalize({"curves": summaries}),
                curves=summaries,
            )
        result[group] = dict(
            coverage=dict(coverage), oracle=metrics, points=improvements
        )
    return result


def stratum(geometry):
    amount = sum(geometry["amount"])
    return geometry["family"], ("small" if amount <= 4 else "large")


def screen(rows, rules):
    report = []
    for row in rows:
        admitted = [
            label
            for label in row["labels"]
            if stratum(label["geometry"]) in rules and max(label["predicted"]) < 0
        ]
        if admitted:
            chosen = min(admitted, key=lambda x: max(x["predicted"]))
            report.append(
                dict(
                    frame=row["frame"],
                    axes=chosen["actual"],
                    stratum=stratum(chosen["geometry"]),
                )
            )
    return report


def geometry():
    rows = {
        key: [read_json(p) for p in sorted((RANKPAIR / "probe" / key).glob("*.json"))]
        for key in ("fit", "holdout")
    }
    stats = defaultdict(dict)
    for split, records in rows.items():
        for row in records:
            for label in row["labels"]:
                group = stratum(label["geometry"])
                bucket = stats[group].setdefault(
                    split, dict(frames=set(), positive=0, bad=0, n=0)
                )
                axes = label["actual"]
                bucket["frames"].add(row["frame"])
                bucket["positive"] += max(axes) < 0
                bucket["bad"] += max(axes) > 0
                bucket["n"] += 1
    admitted = {
        k
        for k, v in stats.items()
        if "fit" in v
        and v["fit"]["positive"] >= 3
        and len(v["fit"]["frames"]) >= 2
        and not v["fit"]["bad"]
    }
    for item in stats.values():
        for split in item.values():
            split["frames"] = sorted(split["frames"])
    return dict(
        strata={"/".join(k): v for k, v in stats.items()},
        admitted=sorted(admitted),
        choices={k: screen(v, admitted) for k, v in rows.items()},
        note="採点は予測だけを利用。保持済みのActual候補に対する診断。",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(
        a.output, dict(oracle=oracle(), geometry=geometry(), deployable_result=False)
    )


if __name__ == "__main__":
    main()
