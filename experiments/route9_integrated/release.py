"""Selector互換の書き出しと、厳密な4指標での選定。"""

from contextlib import contextmanager
import fcntl
from pathlib import Path
import shutil
import time

import torch

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json, worker_for
from experiments.route9_online.evaluate import GROUPS, no_worse
from experiments.route9_precision.learner import save
from experiments.route9_selector.candidates import PROTOCOL
from experiments.route9_selector.evaluate import Selector, evaluate, infer
from experiments.route9_online.run import Budget
from utils.bdrate.io import sha256

BASE = Path("/data/maejima/log/independent_experiments/route9_selector_20261212")
SHA = "453012fb757a742a4d133729b0689988296c0d9399c14c126c1d9c7bd5c987d0"


@contextmanager
def validation_lock(run):
    with (run / ".validation.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def evaluation_waiting(run):
    with (run / ".validation.lock").open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def pin_checkpoint(run, path):
    # 開いたinodeをコピーするので、学習中にlast.pthがreplaceされても読み込み元は一定。
    folder = run / "validation_snapshots"
    folder.mkdir(exist_ok=True)
    temp = folder / ".copy.tmp"
    with path.open("rb") as source, temp.open("wb") as target:
        shutil.copyfileobj(source, target)
    fixed = folder / (sha256(temp) + ".pth")
    if fixed.exists():
        temp.unlink()
    else:
        temp.chmod(0o444)
        temp.replace(fixed)
    return fixed


def protect(run, foundation):
    src = BASE / "formal"
    metadata = read_json(src / "selected.json")
    if metadata["sha256"] != SHA or sha256(Path(metadata["checkpoint"])) != SHA:
        raise ValueError("保護対象SelectorのSHA-256が不一致")
    dst = run / "protected" / "selector.pth"
    if not dst.exists():
        tmp = dst.with_suffix(".tmp")
        shutil.copyfile(metadata["checkpoint"], tmp)
        tmp.chmod(0o444)
        tmp.replace(dst)
    if sha256(dst) != SHA:
        raise ValueError("保護コピーのSHA-256が不一致")
    init = torch.load(dst, map_location="cpu")
    actor = init["actor"]
    if actor["proposal"] != PROTOCOL or actor["bundle"] != foundation.bundle:
        raise ValueError("ActorとSelectorの依存関係が不一致")
    path = Path(actor["checkpoint"])
    if sha256(path) != actor["sha256"]:
        raise ValueError("SelectorのActor重みが不一致")
    local = dst.parent / "selector_actor.pth"
    if not local.exists():
        tmp = local.with_suffix(".tmp")
        shutil.copyfile(path, tmp)
        tmp.chmod(0o444)
        tmp.replace(local)
    if sha256(local) != actor["sha256"]:
        raise ValueError("保護コピーのActor重みが不一致")
    if not (dst.parent / "selector_reference.json").exists():
        atomic_json(
            dst.parent / "selector_reference.json",
            {
                "checkpoint": str(dst),
                "sha256": SHA,
                "actor_sha256": actor["sha256"],
                **{g: metadata[g] for g in GROUPS},
            },
        )
    return init, torch.load(local, map_location="cpu")


def export(run, checkpoint):
    checkpoint = checkpoint.resolve()
    sha = sha256(checkpoint)
    path = run / "exports" / sha / "selector.pth"
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        p = torch.load(checkpoint, map_location="cpu")
        if p.get("base_sha256") != SHA or p.get("integrated_version") != 1:
            raise ValueError("互換のない統合checkpoint")
        # Actorの参照先自体を固定する。last.pth上書きの影響を受けない。
        fixed = path.parent / "checkpoint.pth"
        temp = fixed.with_suffix(".tmp")
        shutil.copyfile(checkpoint, temp)
        if sha256(temp) != sha:
            raise ValueError("書き出し中にcheckpointが更新されました")
        temp.chmod(0o444)
        temp.replace(fixed)
        save(
            path,
            dict(
                spec=p["spec"],
                model=p["value"],
                offsets=p["offsets"],
                actor=dict(
                    checkpoint=str(fixed.resolve()),
                    sha256=sha,
                    bundle=p["bundle"],
                    proposal=PROTOCOL,
                ),
            ),
        )
        path.chmod(0o444)
    return path


def seed_cache(run):
    # 古い品質ログは同一Native契約・座標digest・法線/peakからしか参照されない。
    origins = (BASE / "formal",)
    for origin in origins:
        for src in (origin / "actual_cache").glob("*/*/*/*/*/row.json"):
            dst = run / "actual_cache" / src.relative_to(origin / "actual_cache")
            dst.parent.mkdir(parents=True, exist_ok=True)
            if not dst.exists():
                shutil.copyfile(src, dst)


def validate(run, cp, foundation, limit):
    path = export(run, cp)
    update = len(torch.load(cp, map_location="cpu")["history"])
    selector = Selector(path, foundation)
    published = run / "validation" / sha256(path)[:16]
    if (published / "integrated.json").is_file():
        return published
    working = run / "validation_work"
    working.mkdir(exist_ok=True)
    seed_cache(working)
    budget = Budget(run / "validation_actual.json", limit)
    if update == 0:
        saved = BASE / "formal" / "validation" / SHA[:16]
        # 更新0は重みと決定規則を先に照合し、同じ72点の保存済み測定を使う。
        zero = Selector(BASE / "formal" / "trials" / (SHA + ".pth"), foundation)
        for a, b in ((zero.actor, selector.actor), (zero.model, selector.model)):
            if not all(
                torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items()
            ):
                raise ValueError("更新0の推論重みが一致しません")
        if zero.offset != selector.offset:
            raise ValueError("更新0の校正が一致しません")
        folder = working / "validation" / sha256(path)[:16]
        for group in GROUPS:
            dst = folder / group
            dst.mkdir(parents=True, exist_ok=True)
            previous = read_json(saved / group / "summary.json")
            atomic_json(
                dst / "summary.json",
                dict(
                    previous,
                    update=0,
                    actual=0,
                    checkpoint_sha256=sha256(path),
                    source=str(saved / group),
                ),
            )
    else:
        worker = worker_for(run / f"validation_native_{time.time_ns()}")
        try:
            folder = evaluate(working, path, foundation, selector, worker, budget)
        finally:
            worker.close()
        for group in GROUPS:
            p = folder / group / "summary.json"
            atomic_json(p, dict(read_json(p), update=update))
    atomic_json(
        folder / "integrated.json",
        dict(
            update=update,
            integrated=str(cp.resolve()),
            integrated_sha256=sha256(cp),
            export=str(path),
            export_sha256=sha256(path),
        ),
    )
    published.parent.mkdir(exist_ok=True)
    folder.rename(published)
    return published


def choose_best(run):
    reference = read_json(run / "protected" / "selector_reference.json")
    previous = (
        read_json(run / "selected.json")
        if (run / "selected.json").exists()
        else reference
    )
    if sha256(Path(previous["checkpoint"])) != previous["sha256"]:
        raise ValueError("選定済みcheckpointが不一致")
    chosen = previous
    for folder in sorted((run / "validation").glob("*")):
        p = folder / "integrated.json"
        if not p.exists():
            continue
        trial = read_json(p)
        reports = [read_json(folder / g / "summary.json") for g in GROUPS]
        metrics = {r["group"]: r["score"] for r in reports}
        if not all(
            r["checkpoint_sha256"] == trial["export_sha256"] and not r["test_used"]
            for r in reports
        ):
            raise ValueError("Validationの計測契約が不一致")
        if all(no_worse(metrics[g], chosen[g]) for g in GROUPS) and any(
            metrics[g][m] < chosen[g][m] - 1e-8 for g in GROUPS for m in ("d1", "d2")
        ):
            path = Path(trial["export"])
            if sha256(path) != trial["export_sha256"]:
                raise ValueError("選定対象の書き出しが一致しない")
            chosen = dict(
                trial, **metrics, checkpoint=str(path), sha256=trial["export_sha256"]
            )
    atomic_json(run / "selected.json", chosen)
    return chosen


def inference(run, source, input_path, width, output, foundation):
    if source is None:
        status = run / "selected.json"
        selected = read_json(
            status if status.exists() else run / "protected" / "selector_reference.json"
        )
        path = Path(selected["checkpoint"])
        if sha256(path) != selected["sha256"]:
            raise ValueError("選定済みSelectorの署名が不一致")
    else:
        path = export(run, source)
    infer(run, path, input_path, width, output, foundation, True)
