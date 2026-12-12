import json
import os
from pathlib import Path

import torch

from experiments.route9.fast_worker import FastWorker
from experiments.route9_refine.policy import SplitPolicy
from experiments.route9_refine.run import SOURCE
from utils.bdrate.io import sha256


PREVIOUS = SOURCE.parent / "route9_coverage_20261209"
REFERENCE = PREVIOUS / "amount/validation/000016/summary.json"
INITIAL = PREVIOUS / "releases/51149d67522c/checkpoint.pth"
SETTINGS = dict(temperature=2.0, epsilon=0.1, count_width=0.02)


def read_json(path):
    return json.loads(Path(path).read_text())


def initialize():
    if sha256(INITIAL) != read_json(PREVIOUS / "report/released_model.json")["sha256"]:
        raise ValueError("保護済みcheckpointとhashが一致しません")
    torch.set_num_threads(2)
    agent = SplitPolicy(INITIAL, freeze_root=True).eval().requires_grad_(False)
    config = torch.load(INITIAL, map_location="cpu")["refine_config"]
    return agent, config, read_json(SOURCE / "protocol.json")


def worker_for(path):
    # 空きの多い環境では割当上限を変更しても同じ非タイルのNative契約を使える。
    memory_mib = int(os.environ.get("ROUTE9_JOINT_NATIVE_MEMORY_MIB", "3072"))
    worker = FastWorker(path, backend="hybrid", threads=2, memory_mib=memory_mib)
    if worker.contract != read_json(SOURCE / "native_contract.json")["contract"]:
        worker.close()
        raise ValueError("保存済み比較とNative契約が一致しません")
    return worker
