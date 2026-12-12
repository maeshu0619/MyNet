"""凍結モデル、分割、Codec契約を保護し、比較元と同じPlanを作る。"""

import shutil
from collections import OrderedDict
from pathlib import Path

import torch

from experiments.route9.fast_environment import digest
from experiments.route9.run import atomic_json
from experiments.route9_joint.common import INITIAL, SOURCE, read_json, worker_for
from experiments.route9_precision.learner import Ranker
from experiments.route9_precision.plan import BASE_SHA, DEVELOPMENT_FRAMES, RELEASE
from experiments.route9_precision.study import Observations
from experiments.route9_joint.value import ValuePolicy, initial_state
from experiments.route9_refine.policy import SplitPolicy
from experiments.route9_toprefine import plan
from experiments.route9_toprefine.candidates import CandidateSet
from experiments.route9_toprefine.model import choose, load
from utils.bdrate.io import sha256
from utils.bdrate.route5_actual import default_settings

PRIOR = SOURCE.parent / "route9_toprefine_20261210"
TOP_SHA = "1b1f55174563bf48c3354b382fce79beb9291c883efb8ee4c26abe8b1c823e8a"
ROOT_SHA = "6c443ebd128eb5c1ede21f712eebccb243eb720d2beec6ae8ef4aee076024ce1"
PREPROCESS_SHA = "4bf0b0108ef1a50ae941f16cb3c5f28fdee1f8df648d9b5bcd9112df70aa0667"
COMPARISON = "huber_full_top_full_top_existing_top_seed"


def references():
    top = read_json(PRIOR / "selected.json")
    fine = read_json(plan.MANIFEST)
    prune = read_json(RELEASE)
    contract = read_json(SOURCE / "native_contract.json")
    roles = {
        "root.pth": (INITIAL, ROOT_SHA),
        "prune.pth": (Path(prune["checkpoint"]), BASE_SHA),
        "fine.pth": (Path(fine["checkpoint"]), plan.SHA),
        "top.pth": (Path(top["checkpoint"]), TOP_SHA),
        "protocol.json": (SOURCE / "protocol.json", None),
        "native_contract.json": (SOURCE / "native_contract.json", None),
        "selected_reference.json": (PRIOR / "selected.json", None),
    }
    for group in ("fixed", "development"):
        roles[f"{group}.json"] = (
            PRIOR / "evaluation" / f"{group}_{COMPARISON}" / "summary.json",
            None,
        )
    settings = default_settings("cpu")
    for key, h in contract["signature"]["weights"].items():
        roles[f"native_{key}.pth"] = (Path(settings[key]), h)
    return roles


def protect(run):
    path = run / "protected"
    path.mkdir(parents=True, exist_ok=True)
    receipt = {}
    for name, (source, expected) in references().items():
        h = sha256(source)
        if expected is not None and h != expected:
            raise ValueError(f"参照hash不一致: {source}")
        copy = path / name
        if not copy.exists():
            temp = path / (name + ".tmp")
            shutil.copyfile(source, temp)
            temp.chmod(0o444)
            temp.replace(copy)
        if sha256(copy) != h:
            raise ValueError(f"保護コピーのhash不一致: {copy}")
        receipt[name] = dict(source=str(source), sha256=h)
    prior = read_json(path / "selected_reference.json")
    for group in ("fixed", "development"):
        result = read_json(path / f"{group}.json")["models"]["top_existing"]
        if result["score"] != prior[group] or any(
            m["valid"] != 4 for m in result["curves"]
        ):
            raise ValueError(f"{group}の基準集計不一致")
    manifest = path / "hashes.json"
    if manifest.exists():
        if read_json(manifest) != receipt:
            raise ValueError("比較条件の変更")
    else:
        atomic_json(manifest, receipt)
        manifest.chmod(0o444)
    # 任意入力のPrune100%観測には凍結42.pthも使う。
    from models.route6.model import DEFAULT_CHECKPOINT

    if sha256(DEFAULT_CHECKPOINT) != PREPROCESS_SHA:
        raise ValueError("凍結42.pthのhash不一致")
    saved = path / "observations_42.pth"
    if not saved.exists():
        tmp = path / "observations_42.tmp"
        shutil.copyfile(DEFAULT_CHECKPOINT, tmp)
        tmp.chmod(0o444)
        tmp.replace(saved)
    if sha256(saved) != PREPROCESS_SHA:
        raise ValueError("凍結42.pthの保護コピー不一致")
    extra = path / "observations_42.json"
    if not extra.exists():
        atomic_json(extra, dict(source=str(DEFAULT_CHECKPOINT), sha256=PREPROCESS_SHA))
        extra.chmod(0o444)
    return path


class Foundation:
    def __init__(self, run):
        p = protect(run)
        torch.set_num_threads(2)
        self.root = SplitPolicy(p / "root.pth", freeze_root=True)
        self.config = torch.load(p / "root.pth", map_location="cpu")["refine_config"]
        self.prune = ValuePolicy()
        self.prune.load_state_dict(
            torch.load(p / "prune.pth", map_location="cpu")["value"]
        )
        self.fine = Ranker()
        self.fine.load_state_dict(
            torch.load(p / "fine.pth", map_location="cpu")["model"]
        )
        self.top, self.trial = load(p / "top.pth")
        for model in (self.root, self.prune, self.fine, self.top):
            model.eval().requires_grad_(False)
        protocol = read_json(p / "protocol.json")
        self.groups = {
            "train": [
                row
                for i, row in enumerate(protocol["train"])
                if i not in DEVELOPMENT_FRAMES
            ],
            "development": [protocol["train"][i] for i in DEVELOPMENT_FRAMES],
            "fixed": protocol["validation"],
        }
        hashes = [
            {r["entry"]["source_sha256"] for r in rows} for rows in self.groups.values()
        ]
        if sum(map(len, hashes)) != len(set.union(*hashes)):
            raise ValueError("訓練とValidationで入力hashが重複")
        self.reference = read_json(p / "selected_reference.json")
        self.bundle = sha256(p / "hashes.json")

    def setup(self, env, width):
        root, done, _ = initial_state(env, self.root, self.config, width)
        if done or width < 1.25:
            return root, None, {"family": "Stop"}
        pool = CandidateSet(
            env, self.config["structural_budget"], self.prune, self.fine
        )
        if width <= 1.75:
            anchor, _ = choose(pool, self.top, *self.trial[3:])
        else:
            anchor = pool.anchor
        return root, pool, anchor


class Environment(Observations):
    def encode(self, points):
        relative = (
            Path(self.worker.contract)
            / self.entry["source_sha256"]
            / str(self.v)
            / digest(points)
            / self.metric_key
            / "row.json"
        )
        for origin in (PRIOR, plan.PREVIOUS):
            source = origin / "actual_cache" / relative
            if source.exists():
                self.reused_calls += 1
                return read_json(source)
        return super().encode(points)


class Environments:
    def __init__(self, run, worker, budget, keep=2):
        self.run, self.worker, self.budget = run, worker, budget
        self.keep = keep
        self.items = OrderedDict()

    def get(self, record):
        key = record["entry"]["id"]
        env = self.items.pop(key, None)
        if env is None:
            env = Environment(self.run, record, self.worker, self.budget)
        self.items[key] = env
        if len(self.items) > self.keep:
            self.items.popitem(last=False)[1].close()
        return env

    def close(self):
        for env in self.items.values():
            env.close()
