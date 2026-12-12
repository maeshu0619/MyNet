"""正式BD-rate、実測と再利用の件数、学習記録を一覧化する。"""
import argparse
import csv
import json
import shutil
from collections import Counter, defaultdict
from pathlib import Path

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from utils.bdrate.io import sha256

from . import plan
from .edits import identity
from .evaluate import improved, no_worse


def read_optional(path):
    return read_json(path) if path.exists() else {}


def trained(output):
    return {
        p.parent.name: read_json(p)
        for p in sorted((output / "training").glob("*/training.json"))
    }


def collect_bank(output):
    states = []
    totals = Counter()
    unique = set()
    types = defaultdict(Counter)
    for subtree in ("bank", "bank_extension", "bank_fine_plus"):
        for f in sorted((output / subtree).glob("*.json")):
            d = read_json(f)
            totals.update(
                new_actual=d["new_actual"],
                cache_calls=d["reused"],
                state_count=1,
                candidate_count=len(d["samples"]),
            )
            good = []
            for sample in d["samples"]:
                a = sample["action"]
                unique.add((d["frame"], d["voxel"], identity(a)))
                key = a["variant"]
                t = types[key]
                t["tested"] += 1
                t["new_actual"] += sample["new_actual"]
                if sample["y"] is None:
                    t["outside_or_invalid"] += 1
                    continue
                t["teacher"] += 1
                if max(sample["y"]) < 0:
                    t["dual_gain"] += 1
                    good.append(sample)
            best = min(good, key=lambda r: max(r["y"])) if good else None
            states.append(
                dict(
                    frame=d["frame"],
                    voxel=d["voxel"],
                    samples=len(d["samples"]),
                    seconds=d["seconds"],
                    new_actual=d["new_actual"],
                    best=best,
                )
            )
    totals["distinct_candidate_count"] = len(unique)
    return dict(
        totals=totals,
        types=types,
        states=states,
        measured_state_seconds=sum(r["seconds"] for r in states),
    )


def metric_str(s, m):
    v = (s or {}).get(m)
    return "—" if v is None else f"{v:+.3f}%"


def update_report(output):
    training = trained(output)
    bank = collect_bank(output)
    tables = {
        k: read_optional(output / "evaluation" / k / "summary.json")
        for k in (
            "fixed",
            "development",
            "fixed_extension",
            "development_extension",
            "fixed_fine_plus",
            "development_fine_plus",
            "fixed_specialists",
            "development_specialists",
            "fixed_low_width",
            "development_low_width",
        )
    }
    fixed = tables["fixed"].get("models", {})
    development = tables["development"].get("models", {})
    fixed.update(tables["fixed_extension"].get("models", {}))
    development.update(tables["development_extension"].get("models", {}))
    fixed.update(tables["fixed_fine_plus"].get("models", {}))
    development.update(tables["development_fine_plus"].get("models", {}))
    fixed.update(tables["fixed_specialists"].get("models", {}))
    development.update(tables["development_specialists"].get("models", {}))
    fixed.update(tables["fixed_low_width"].get("models", {}))
    development.update(tables["development_low_width"].get("models", {}))
    base = fixed.get("Protected", {}).get("score")
    dev_base = development.get("Protected", {}).get("score")
    qualified = [
        n
        for n in training
        if improved(fixed.get(n, {}).get("score"), base)
        and no_worse(development.get(n, {}).get("score"), dev_base)
    ]
    short = {t[0] for t in plan.TRIALS}

    def order(n):
        return (
            max(fixed[n]["score"][m] - base[m] for m in ("d1", "d2")),
            sum(fixed[n]["score"].values()),
            n,
        )

    initially = [n for n in qualified if n in short]
    best = min(initially, key=order) if initially else None
    for n in sorted(set(qualified) - short, key=order):
        if best is None or (
            improved(fixed[n]["score"], fixed[best]["score"])
            and no_worse(development[n]["score"], development[best]["score"])
        ):
            best = n
    release = read_json(plan.RELEASE)
    checkpoint, fingerprint = release["checkpoint"], plan.BASE_SHA
    if best:
        item = training[best]
        fingerprint = item["checkpoint_sha256"]
        folder = output / "releases" / fingerprint[:12]
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / "checkpoint.pth"
        if not path.exists():
            tmp = folder / "checkpoint.tmp"
            shutil.copyfile(item["checkpoint"], tmp)
            tmp.replace(path)
        if sha256(path) != fingerprint:
            raise ValueError("公開checkpointのhash不一致")
        checkpoint = str(path)
    selection = dict(
        name=best or "Protected",
        checkpoint=checkpoint,
        checkpoint_sha256=fingerprint,
        protected_checkpoint_sha256=plan.BASE_SHA,
        fixed=(fixed[best]["score"] if best else base) or release["score"],
        development=development.get(best or "Protected", {}).get("score"),
        test_used=False,
        status="new_both_improved" if best else "protected",
        formal_stages={
            k: {
                "new_actual": t["new_actual"],
                "distinct_nonroot": t["distinct_nonroot"],
            }
            for k, t in tables.items()
            if t
        },
        target_achieved=bool(
            best and all(v <= -5.0 for v in fixed[best]["score"].values())
        ),
    )
    atomic_json(output / "selected.json", selection)
    atomic_json(output / "measurements_summary.json", bank)
    rows = []
    for n, item in training.items():
        f = fixed.get(n, {})
        d = development.get(n, {})
        _, seed, objective, mode, margin = item["trial"]
        score = f.get("score", {})
        valid = {
            r["metric"]: r["valid"]
            for r in f.get("curves", ())
            if r["method"] == "Network" and r["interpolator"] == "akima"
        }
        rows.append(
            dict(
                trial=n,
                seed=seed,
                objective=objective,
                mode=mode,
                margin=margin,
                updates=item["updates"],
                states=item["train_states"],
                train_measured=item["measured"],
                training_seconds=item["seconds"],
                rank_before=item["before"]["rank"],
                rank_after=item["after"]["rank"],
                positive_probability_before=item["before"]["positive_prob"],
                positive_probability_after=item["after"]["positive_prob"],
                clip=item["clipped"],
                amount=f.get("chosen_amount"),
                where_new=f.get("where_new"),
                where_restored=f.get("where_restored"),
                changed_points=f.get("changed_points"),
                new_actual_first=f.get("actual_first_union"),
                d1=(score or {}).get("d1"),
                d2=(score or {}).get("d2"),
                pchip_d1=f.get("pchip", {}).get("d1"),
                pchip_d2=f.get("pchip", {}).get("d2"),
                d1_valid=valid.get("d1"),
                d2_valid=valid.get("d2"),
                dev_d1=(d.get("score") or {}).get("d1"),
                dev_d2=(d.get("score") or {}).get("d2"),
            )
        )
    if rows:
        with (output / "trials.csv").open("w") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    text = [
        "# Route9 分散編集の精密化",
        "",
        f"採用結果は {selection['name']}。固定ValidationはD1 {metric_str(selection['fixed'],'d1')}、D2 {metric_str(selection['fixed'],'d2')}。独立Testは使用していない。",
        "",
        "## 比較条件",
        "",
        "凍結Rootと分散Prune専用checkpoint bcf0dfe7a577を開始点にした。固定Validationと開発Validationは各4フレーム×9点。無効な曲線が1本でもあれば該当指標の正式な平均は計上しない。",
        "",
        f"共通訓練バンクは{bank['totals']['candidate_count']}候補、新規Actual {bank['totals']['new_actual']}件、再利用呼出し{bank['totals']['cache_calls']}件。候補評価を全試行で共有した。",
        "",
        "| 方式 | Seed | 更新 | 教師数 | D1 Akima | D2 Akima | 開発D1 | 開発D2 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
        f"| 保護済み | — | — | — | {metric_str(base,'d1')} | {metric_str(base,'d2')} | {metric_str(dev_base,'d1')} | {metric_str(dev_base,'d2')} |",
    ]
    for r in rows:
        n = r["trial"]
        text.append(
            f"| {n} | {r['seed']} | {r['updates']} | {r['train_measured']} | {metric_str(fixed.get(n,{}).get('score'),'d1')} | {metric_str(fixed.get(n,{}).get('score'),'d2')} | {metric_str(development.get(n,{}).get('score'),'d1')} | {metric_str(development.get(n,{}).get('score'),'d2')} |"
        )
    text.extend(
        ["", "## 実測の内訳", "", "| 変更 | 合法候補 | 実測ラベルあり | 両指標改善 |", "|---|---:|---:|---:|"]
    )
    for kind, count in sorted(bank["types"].items()):
        text.append(
            f"| {kind} | {count['tested']} | {count['teacher']} | {count['dual_gain']} |"
        )
    text.extend(
        [
            "",
            "試行別のAmount・Where・PCHIP・候補順位・推定確率は trials.csv。全36点の実測とRootのみのBD-rateは evaluation/。",
        ]
    )
    (output / "REPORT.md").write_text("\n".join(text) + "\n")
    return selection


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    print(json.dumps(update_report(args.output), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
