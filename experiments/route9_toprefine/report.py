"""実測選択Regretと全点Validationを集計し、元checkpointを保護する。"""
import argparse
import csv
import shutil
from collections import Counter
from pathlib import Path

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from utils.bdrate.io import sha256

from . import plan
from .candidates import identity

METRICS = ("d1", "d2")


def data_summary(output):
    detail = {}
    source_types = {}
    audits = []
    for group in ("bank", "bank_follow"):
        files = sorted((output / group).glob("*.json"))
        rows = [read_json(f) for f in files]
        kinds = {}
        for case in rows:
            known = []
            for r in case["samples"]:
                name = r["action"]["proposer"]
                d = kinds.setdefault(name, Counter())
                d.update(tested=1, fresh=r["new_actual"])
                if r["y"] is None:
                    d.update(out_of_support=1)
                    continue
                known.append(r)
                d.update(labelled=1, dual_gain=int(max(r["y"]) < 0))
            best = max([0.0] + [-max(y["y"]) for y in known])
            approx = [-max(y["x"][43:45]) for y in known]
            j = int(np.argmax(approx)) if known else -1
            audits.append(
                dict(
                    frame=case["frame"],
                    width=case["voxel"],
                    stage=group,
                    best_measured_gain=best,
                    estimate_choice_regret=best + max(known[j]["y"])
                    if j >= 0 and approx[j] > 0.08
                    else best,
                    estimate_choice_overoptimistic=bool(
                        j >= 0 and approx[j] > 0.08 and max(known[j]["y"]) >= 0
                    ),
                )
            )
        identities = {
            (d["frame"], d["voxel"], identity(s["action"]))
            for d in rows
            for s in d["samples"]
        }
        detail[group] = dict(
            states=len(rows),
            candidate_evaluations=sum(len(d["samples"]) for d in rows),
            distinct=len(identities),
            Actual=sum(d["new_actual"] for d in rows),
            cache=sum(d["reused"] for d in rows),
            seconds=sum(d["seconds"] for d in rows),
            peak_native_gpu_mib=max(
                (
                    s["rd"]["actual"].get("peak_GPU_MiB", 0.0)
                    for d in rows
                    for s in d["samples"]
                ),
                default=0.0,
            ),
        )
        source_types[group] = kinds
    return detail, source_types, audits


def metric(d, m):
    value = (d or {}).get(m)
    return "—" if value is None else f"{value:+.4f}%"


def qualifies(after, before, strict=False):
    if not after or not before:
        return False
    return all(
        after[m] < before[m] - 1e-8 if strict else after[m] <= before[m]
        for m in METRICS
    )


def training_plot(output, fits):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(3, 1, figsize=(8.5, 8), sharex=True)
    for name, info in fits.items():
        h = info["history"]
        for ax, key in zip(axes, ("loss", "regret", "gradient_l2")):
            ax.plot([v["step"] for v in h], [v[key] for v in h], label=name)
    for ax, title in zip(
        axes,
        (
            "Training loss (objective-specific)",
            "Selection regret (training bank)",
            "Gradient L2 before clip",
        ),
    ):
        ax.set_ylabel(title)
        ax.grid(True, alpha=0.25)
    axes[0].legend(fontsize=8, ncols=2)
    axes[-1].set_xlabel("Optimizer update")
    fig.tight_layout()
    fig.savefig(output / "training_curves.png", dpi=160)
    plt.close(fig)


def selected_points(output, best):
    rows = []
    groups = set()
    for folder in sorted((output / "evaluation").glob("*/summary.json")):
        meta = read_json(folder)
        if best not in meta["models"] or meta["group"] in groups:
            continue
        groups.add(meta["group"])
        for p in sorted(folder.parent.glob("*/q_*.json")):
            current = read_json(p)
            record = dict(group=meta["group"], frame=p.parent.name, width=current["q"])
            for label in dict.fromkeys(("Root", "Prune", "Protected", best)):
                rd = current["rd"][label]
                record.update(
                    {f"{label}_{k}": rd[k] for k in ("bits", "d1_psnr", "d2_psnr")}
                )
            action = current["choices"].get(best, {})
            record.update(
                changed=action.get("changed", False), **action.get("action", {})
            )
            rows.append(record)
    if rows:
        keys = list(dict.fromkeys(k for row in rows for k in row))
        with (output / "selected_rd_points.csv").open("w") as file:
            writer = csv.DictWriter(file, keys)
            writer.writeheader()
            for row in sorted(rows, key=lambda r: (r["group"], r["frame"], r["width"])):
                writer.writerow(row)


def report(output):
    fit = {
        p.parent.name: read_json(p)
        for p in sorted((output / "training").glob("*/fit.json"))
    }
    groups = {n: {} for n in ("fixed", "development")}
    formal = {}
    for p in sorted((output / "evaluation").glob("*/summary.json")):
        d = read_json(p)
        formal[p.parent.name] = d["new_actual"]
        groups[d["group"]].update(d["models"])
    protected = read_json(output / "protected" / "selected.json")
    candidates = [
        n
        for n in fit
        if all(
            qualifies(
                groups[g].get(n, {}).get("score"), protected[g], strict=g == "fixed"
            )
            for g in groups
        )
    ]
    key = lambda n: (
        max(groups["fixed"][n]["score"][m] - protected["fixed"][m] for m in METRICS),
        sum(groups["fixed"][n]["score"].values()),
        n,
    )
    best = min(candidates, key=key) if candidates else "Protected"
    checkpoint = (
        fit[best]["checkpoint"]
        if candidates
        else str(output / "protected" / "checkpoint.pth")
    )
    h = sha256(checkpoint)
    if candidates:
        release = output / "releases" / h[:12] / "checkpoint.pth"
        release.parent.mkdir(parents=True, exist_ok=True)
        if not release.exists():
            shutil.copyfile(checkpoint, release)
            release.chmod(0o444)
        if sha256(release) != h:
            raise ValueError("配布checkpointのハッシュ不一致")
        checkpoint = str(release)
    selected = dict(
        name=best,
        checkpoint=checkpoint,
        checkpoint_sha256=h,
        protected_checkpoint_sha256=plan.SHA,
        fixed=groups["fixed"].get(best, {}).get("score", protected["fixed"]),
        development=groups["development"]
        .get(best, {})
        .get("score", protected["development"]),
        fixed_pchip=groups["fixed"].get(best, {}).get("pchip"),
        development_pchip=groups["development"].get(best, {}).get("pchip"),
        test_used=False,
        formal_new_actual=formal,
        adopted_new=bool(candidates),
    )
    atomic_json(output / "selected.json", selected)
    selected_points(output, best)
    counts, kinds, audits = data_summary(output)
    atomic_json(
        output / "diagnostics.json", dict(counts=counts, kinds=kinds, audits=audits)
    )
    titles = [
        "model",
        "seed",
        "objective",
        "updates",
        "labels",
        "cv_regret",
        "cv_rank",
        "cv_positive",
        "cv_false_select",
        "fixed_d1",
        "fixed_d2",
        "fixed_pchip_d1",
        "fixed_pchip_d2",
        "dev_d1",
        "dev_d2",
        "dev_pchip_d1",
        "dev_pchip_d2",
        "amounts",
        "changes",
        "proposals",
    ]
    rows = []
    for n, a in fit.items():
        f = groups["fixed"].get(n, {})
        d = groups["development"].get(n, {})
        cv = a["heldout"]
        rows.append(
            dict(
                model=n,
                seed=a["trial"][1],
                objective=a["trial"][2],
                updates=a["updates"],
                labels=a["candidate_labels"],
                cv_regret=cv["regret"],
                cv_rank=cv["accuracy"],
                cv_positive=cv["positive"],
                cv_false_select=cv["false_select"],
                **{
                    x + m: (y or {}).get(m)
                    for x, y in (
                        ("fixed_", f.get("score")),
                        ("fixed_pchip_", f.get("pchip")),
                        ("dev_", d.get("score")),
                        ("dev_pchip_", d.get("pchip")),
                    )
                    for m in METRICS
                },
                amounts=f.get("amounts"),
                changes=f.get("changed"),
                proposals=f.get("kinds"),
            )
        )
    if rows:
        with (output / "trials.csv").open("w") as s:
            w = csv.DictWriter(s, titles)
            w.writeheader()
            w.writerows(rows)
        training_plot(output, fit)
    text = [
        "# Route9 分散編集の上位候補と同予算配置の検証",
        "",
        f"選定は {best}。固定D1 {metric(selected['fixed'],'d1')}、D2 {metric(selected['fixed'],'d2')}。独立Testは使用していない。",
        "",
        "## 正式結果",
        "",
        "各Validationで4フレーム×9点。全フレームで正式なAkima曲線を計算できた場合だけ平均を記載する。固定・開発のデータは訓練に使用しない。",
        "",
        "| 方式 | 更新 | 固定 D1 | 固定 D2 | 開発 D1 | 開発 D2 | LOSO選択Regret |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for n in ("Root", "Prune", "Protected", *fit):
        f = groups["fixed"].get(n, {}).get("score")
        d = groups["development"].get(n, {}).get("score")
        a = fit.get(n, {})
        cv = a.get("heldout", {}).get("regret")
        text.append(
            f"| {n} | {a.get('updates','—')} | {metric(f,'d1')} | {metric(f,'d2')} | {metric(d,'d1')} | {metric(d,'d2')} | {cv if cv is None else round(cv,4)} |"
        )
    text += [
        "",
        "## Actualと候補",
        "",
        "| 訓練バンク | 条件 | 異なる候補 | 新規Actual | 再利用 |",
        "|---|---:|---:|---:|---:|",
    ]
    for n, c in counts.items():
        text.append(
            f"| {n} | {c['states']} | {c['distinct']} | {c['Actual']} | {c['cache']} |"
        )
    text.extend(("", "| 訓練バンク | 提案 | 両指標改善／測定 |", "|---|---|---:|"))
    for bank, by_kind in kinds.items():
        for name, observed in sorted(by_kind.items()):
            text.append(
                f"| {bank} | {name} | {observed['dual_gain']} / {observed['tested']} |"
            )
    text += [
        "",
        f"正式Validationの新規Actualは{sum(formal.values())}件。候補は各Policyが事前選択した1件だけを符号化し、同一候補は共有した。",
        "",
        "PCHIP、Where、Amount、選択Regretの詳細は trials.csv。ビット数、各PSNR、曲線の有効性、編集範囲は evaluation/ に保存した。",
    ]
    analysis = output / "analysis.md"
    if analysis.exists():
        text.extend(("", analysis.read_text().strip()))
    (output / "REPORT.md").write_text("\n".join(text) + "\n")
    return selected


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    print(report(p.parse_args().output))
