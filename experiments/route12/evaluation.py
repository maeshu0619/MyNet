"""候補確定後にだけActualを実行する固定9点評価。"""

from pathlib import Path
import shutil

import numpy as np
import torch

from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from experiments.route9_allseries.baseline import freeze
from experiments.route9_joint.common import read_json
from utils.bdrate.io import sha256

MIN_WIDTH = 1.75
from experiments.route10.proposal import Decision


def candidates(corpus, preview, state, actor):
    if state.q < getattr(corpus, "min_width", MIN_WIDTH):
        return []
    space = state.actions()
    out, banned, seen = [], [], set()
    for _ in range(2):
        decision = Decision(actor, None, 0.0, 1.0, greedy=True)
        value = space.propose(decision, banned=banned, allow_keep=False)
        if value is None:
            break
        points, plan, x = value
        banned.append(tuple(plan["source"][0]))
        identity = corpus.space_digest(state, points)
        if identity not in seen:
            seen.add(identity)
            out.append(
                dict(
                    points=points,
                    plan=plan,
                    x=x,
                    id=identity,
                    features=preview.features(state, points, identity),
                    probability=float(torch.stack(decision.logp).sum().exp()),
                )
            )
    return out


def choose(options, scorer=None):
    if not options:
        return None
    if scorer is None:
        return options[0]
    scores = [float(scorer(x["features"], x["x"]).min()) for x in options]
    i = int(np.argmax(scores))
    return options[i] if scores[i] > 0 else None


def retained_options(reference, learned):
    """初期Actorの1件だけを上位2枠に残し、もう1枠を学習Actorへ渡す。"""
    if not reference:
        return learned[:2]
    first = reference[0]
    second = next(
        (v for v in [*learned, *reference[1:]] if v["id"] != first["id"]), None
    )
    return [first] if second is None else [first, second]


def choice_row(corpus, state, output, pick):
    saved = output / "result.json"
    output.mkdir(parents=True, exist_ok=True)
    freeze(
        output / "chosen.json",
        dict(id=pick["id"], plan=pick["plan"], probability=pick["probability"])
        if pick is not None
        else dict(id="Keep"),
    )
    if saved.exists():
        return read_json(saved)
    if pick is None:
        row, axes, status = corpus.measure(state, None, None)
    else:
        row, axes, status = corpus.measure(state, pick["points"], pick["features"])
    result = dict(row=row, axes=axes, status=status)
    atomic_json(saved, result)
    return result


def export_inference(out, result):
    row = result["row"]
    sources = [Path(p) for p in row["actual"]["streams"]]
    names = [p.name for p in sources]
    if (
        len(names) != len(set(names))
        or 8 * sum(p.stat().st_size for p in sources) != row["bits"]
    ):
        raise ValueError("推論streamの総物理bitsが一致しない")
    copied = {}
    for source, name in zip(
        [*sources, Path(row["actual"]["decoded_path"])], [*names, "decoded.ply"]
    ):
        target = out / name
        shutil.copyfile(source, target)
        copied[name] = dict(sha256=sha256(target), bytes=target.stat().st_size)
    atomic_json(out / "streams.json", dict(bits=row["bits"], files=copied))


def pair(value, method):
    rows = [value[m][method] for m in ("d1", "d2")]
    if any(x["status"] != "ok" or x.get("strict_status", "ok") != "ok" for x in rows):
        return None
    return [x["bd_rate_percent"] for x in rows]


@torch.no_grad()
def evaluate(
    root, corpus, preview, actor, scorer, names, seed, initial=None, retention=False
):
    points = root / "points"
    methods = {"network": (actor, scorer)}
    if initial is not None:
        other, ref = initial
        methods.update(
            initial=(other, ref), actor_only=(actor, ref), scorer_only=(other, scorer)
        )
        if retention:
            methods.update(retained=(actor, scorer), retained_proxy=(actor, ref))
    full = {}
    for name in names:
        gt, anchor = [], []
        outputs = {m: [] for m in methods}
        diag = []
        for q in corpus.records[name]["entry"]["voxels"]:
            print(f"Route12 evaluation {name} Voxel Size {q}", flush=True)
            state = corpus.state(name, q, seed)
            gt.append(next(r for r in state.gt if r["voxel_size"] == q))
            anchor.append(state.anchor)
            options = {
                id(a): candidates(corpus, preview, state, a)
                for a in {x[0] for x in methods.values()}
            }
            chosen = {m: choose(options[id(a)], s) for m, (a, s) in methods.items()}
            if initial is not None and retention:
                mixed = retained_options(options[id(initial[0])], options[id(actor)])
                chosen.update(
                    retained=choose(mixed, scorer),
                    retained_proxy=choose(mixed, initial[1]),
                )
            for m, plan in chosen.items():
                result = choice_row(corpus, state, points / name / str(q) / m, plan)
                outputs[m].append(result["row"])
            if initial is not None and q in (2.25, 3.0):
                for mode, options_ in (
                    ("updated", options[id(actor)]),
                    ("initial", options[id(initial[0])]),
                ):
                    v = [
                        choice_row(
                            corpus,
                            state,
                            points / name / str(q) / "proposals" / a["id"],
                            a,
                        )
                        for a in options_
                    ]
                    diag.append(
                        dict(
                            q=q,
                            mode=mode,
                            ids=[a["id"] for a in options_],
                            probability=[a["probability"] for a in options_],
                            axes=[a["axes"] for a in v],
                        )
                    )
        full[name] = dict(
            baseline=curves(gt, anchor),
            methods={m: curves(gt, v) for m, v in outputs.items()},
            candidates=diag,
        )
    valid = [
        name for name, res in full.items() if pair(res["baseline"], "akima") is not None
    ]
    matched = [
        (
            pair(full[n]["baseline"], "akima"),
            pair(full[n]["methods"]["network"], "akima"),
        )
        for n in valid
    ]
    exact = all(a is not None for _, a in matched) and bool(valid)
    improved = (
        exact
        and all(all(x <= y + 1e-10 for x, y in zip(v, b)) for b, v in matched)
        and any(any(x < y - 1e-10 for x, y in zip(v, b)) for b, v in matched)
        and len(valid) == len(names)
    )
    score = np.mean([v for b, v in matched], axis=0).tolist() if exact else None
    result = dict(
        by_series=full, valid_series=valid, strict_mean=score,
        improves_unedited=improved, adoptable=False,
        adoption_reason="Research only: nonregression versus old Route10 on fixed/development is unverified",
    )
    atomic_json(root / "summary.json", result)
    return result
