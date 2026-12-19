"""確定レート＋直接SRの参照点に対する形状特徴。"""

import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.spatial import cKDTree
import torch
from torch import nn

from experiments.route5_spatial.sr_worker import SRDiagnosticCodec
from experiments.route9.run import atomic_json
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_joint.common import read_json
from experiments.route9_joint_prediction.formal import sr
from experiments.route9_rd_explore.run import get_grid
from utils.bdrate.io import write_geometry

from .proposal import FEATURES


def geometry(reference, cloud, q):
    # 全候補で同じ位置を参照する決定的サンプル。Original GT品質は使わない。
    ref = reference[
        np.linspace(0, len(reference) - 1, min(4096, len(reference)), dtype=int)
    ]
    recon = cloud[np.linspace(0, len(cloud) - 1, min(4096, len(cloud)), dtype=int)]
    d1 = cKDTree(cloud).query(ref, workers=2)[0] ** 2 / q ** 2
    tree = cKDTree(reference)
    d2, i = tree.query(recon, workers=2)
    neighbors = tree.query(reference[i], k=min(8, len(reference)), workers=2)[1]
    local = reference[neighbors]
    centered = local - local.mean(axis=1, keepdims=True)
    normals = np.linalg.eigh(np.transpose(centered, (0, 2, 1)) @ centered)[1][:, :, 0]
    normal = np.sum((recon - reference[i]) * normals, axis=1) ** 2 / q ** 2
    return np.array(
        [d1.mean(), np.mean(d2 ** 2) / q ** 2, (d1 > 1).mean(), normal.mean()]
    )


class Scorer(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURES + 4, 24), nn.Tanh(), nn.Linear(24, 2)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, preview, structure):
        geo = torch.tensor(preview["geometry"], dtype=torch.float32)
        inputs = torch.cat((torch.tensor(structure, dtype=torch.float32), geo))
        # 学習対象は品質に由来する残差。確定レートを予測し直さない。
        return -float(preview["rate"]) - 0.5 * geo.max() + self.net(inputs)


class Preview:
    def __init__(self, root, reuse=()):
        self.root, self.reuse = root, reuse
        self.proc, self.sr_worker, self.err = None, None, None

    def start(self, *, direct_sr=True):
        base = self.root / f"preview_worker_{time.time_ns()}"
        base.mkdir()
        self.err = (base / "sopa.log").open("w")
        self.proc = subprocess.Popen(
            [
                "/home/maejima/miniconda3/envs/sparsepcgc/bin/python",
                "-B",
                "-m",
                "experiments.route10.rate_worker",
            ],
            cwd=Path(__file__).resolve().parents[2],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.err,
            text=True,
        )
        try:
            if not self.reply().get("ready"):
                raise RuntimeError("確定長workerが起動していない")
            if direct_sr:
                self.sr_worker = SRDiagnosticCodec(base / "sr")
        except BaseException:
            self.close()
            raise

    def reply(self):
        for line in self.proc.stdout:
            if line.startswith("@R10 "):
                break
            self.err.write(line)
            self.err.flush()
        else:
            raise RuntimeError("確定長workerが停止: " + self.err.name)
        out = json.loads(line[5:])
        if "error" in out:
            raise RuntimeError(out["error"])
        return out

    def close(self):
        if self.sr_worker is not None:
            self.sr_worker.close()
            self.sr_worker = None
        if self.proc is not None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
            self.proc.stdout.close()
            self.err.close()
            self.proc = None

    def features(self, state, points, identity):
        relative = Path("previews") / state.name / str(state.q) / identity
        folder = self.root / relative
        saved = folder / "features.json"
        for root in (self.root, *self.reuse):
            path = root / relative / "features.json"
            if path.is_file():
                return read_json(path)
        if self.proc is None:
            self.start()
        folder.mkdir(parents=True, exist_ok=True)
        grid = folder / "grid.ply"
        order = folder / "order.npy"
        write_geometry(grid, points)
        self.proc.stdin.write(json.dumps([str(grid), str(order)]) + "\n")
        self.proc.stdin.flush()
        bits = self.reply()["result"]["predicted_bits"]
        cloud, _ = sr(
            self.sr_worker,
            folder / "sr",
            str(order),
            state.sig["counts"],
            state.sig["origin"],
            state.q,
        )
        reference = get_grid(state.anchor) * state.q
        if not hasattr(state, "before_geometry"):
            state.before_geometry = geometry(reference, decoded(state.anchor), state.q)
        after = geometry(reference, cloud, state.q)
        delta = 100 * np.log((after + 1) / (state.before_geometry + 1))
        result = dict(
            bits=bits,
            rate=float(100 * np.log(bits / state.anchor["bits"])),
            order=str(order),
            geometry=delta.tolist(),
        )
        atomic_json(saved, result)
        return result
