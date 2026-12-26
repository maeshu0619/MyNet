"""Compute the original Route10 observation from the input, with a local cache."""


import hashlib
import time

import numpy as np
import torch

from .realization import compose
from experiments.route8.adapter import Reference
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_environment import digest
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_joint.common import read_json
from experiments.route10.data import Corpus as Route10Corpus, SOURCE, State
from models.route6.model import configuration, forward, load_model
from models.route7.features import context_features
from utils.bdrate.io import read_vertices, sha256, write_geometry


def write_grid(path, grid):
    pending = path.with_name(f"{path.stem}_{time.time_ns()}.tmp.ply")
    try:
        write_geometry(pending, grid)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


class Corpus(Route10Corpus):
    def __init__(self, root, budget, reuse=()):
        super().__init__(root, budget, True, reuse)
        training_hashes = {r["entry"]["source_sha256"] for r in self.groups["train"].values()}
        formal_hashes = {self.records[n]["entry"]["source_sha256"]
                         for group in self.formal.values() for n in group}
        if training_hashes & formal_hashes:
            raise ValueError("A training frame is also in the formal validation split")
        request = self.worker.request
        self.worker.profile_seconds = 0.
        self.worker.profile_requests = 0

        def profiled_request(*args, **kwargs):
            tick = time.perf_counter()
            try:
                return request(*args, **kwargs)
            finally:
                self.worker.profile_seconds += time.perf_counter()-tick
                self.worker.profile_requests += 1

        self.worker.request = profiled_request
        self.observer = None
        self.curves = {}
        self.observer_draw = None
        self.observer_version = None

    def load_observer(self):
        if self.observer is None:
            args = configuration(self.root / "observation_model", "cpu")
            args.route6_allow_adjust = True
            args._global_train_step = 0
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(42)
                self.observer = load_model(self.root / "protected/observations_42.pth",
                                           args, legacy=True).requires_grad_(False)
        return self.observer

    def refresh_observer(self):
        # Scope deterministic observations by the effective learned parameters.
        md = hashlib.sha256()
        for p in self.observer.state_dict().values():
            md.update(p.detach().contiguous().numpy().tobytes())
        self.observer_version = md.hexdigest()[:16]
        for env in self.envs.items.values():
            env.inputs_ready.clear()


    def native_curve(self, name):
        if name not in self.curves:
            record = self.records[name]
            folder = SOURCE / "baselines" / name
            self.curves[name] = (
                [self.native_point(folder / str(q) / "baseline.json")
                 for q in record["entry"]["voxels"]]
                if folder.is_dir() else baseline_rows(record)
            )
        return self.curves[name]

    @staticmethod
    def native_point(path):
        return read_json(path)["native"]

    def observation(self, env, q):
        base = next(row for row in env.frame.base if row["voxel_size"] == q)
        folder = self.root / "live_inputs" / env.entry["source_sha256"] / str(q)
        folder.mkdir(parents=True, exist_ok=True)
        grid_path = folder / "grid.ply"
        # The old proposal reservoir is seeded by the input PLY's byte hash.
        # At identity quantization it used a link to the original PLY, whose
        # bytes can differ from a freshly written binary PLY of the same rows.
        legacy_input = env.frame.ref.folder / f"v_{q}" / "grid.ply"
        if not grid_path.exists():
            grid = Reference(env.entry, folder).grid(read_vertices(env.entry["source"])[0], q)
            write_grid(grid_path, grid)
        else:
            grid = read_vertices(grid_path)[0]
        forward_input = grid_path
        if legacy_input.is_file() and sha256(legacy_input) != sha256(grid_path):
            if not np.array_equal(read_vertices(legacy_input)[0], grid):
                raise ValueError("Live quantization and the inherited unedited grid differ")
            forward_input = legacy_input
        prune_path = folder / ("prune42.ply" if forward_input == grid_path
                               else f"prune42_{sha256(forward_input)[:16]}.ply")
        sampled = self.observer_draw is not None
        seed, step = self.observer_draw if sampled else (42, 0)
        if sampled or self.observer_version:
            label = f"sample_{step}_{seed}" if sampled else "weights_" + self.observer_version
            prune_path = prune_path.with_name(f"{prune_path.stem}_{label}.ply")
        if sampled or not prune_path.exists():
            self.load_observer()
            threads, random_state = torch.get_num_threads(), np.random.get_state()
            try:
                torch.set_num_threads(8)
                np.random.seed(seed)
                self.observer.args._global_train_step = step
                with torch.random.fork_rng(devices=[]), torch.set_grad_enabled(sampled):
                    torch.manual_seed(seed)
                    full, debug, _ = forward(self.observer, grid, forward_input,
                                              env.observer_context[q], q, sampled)
                if sampled:
                    lp = debug.get("_joint_policy_log_prob")
                    if lp is None or not lp.requires_grad or not torch.isfinite(lp).all():
                        raise RuntimeError("The old observation policy did not expose a valid sampled log probability")
                    env.observer_logp = lp
                    env.observer_credit = debug["joint_credit_family"]
                actions = [
                    dict(operation=str(a["operation"]),
                         remove_coords=np.asarray(a["remove_coords"], np.int64).reshape(-1, 3).tolist(),
                         add_coords=np.asarray(a["add_coords"], np.int64).reshape(-1, 3).tolist())
                    for a in debug["single_plan_shadow_teacher"]["candidates"]
                ]
                replay, _ = compose(grid, actions)
                if digest(replay) != digest(full):
                    raise RuntimeError("The inherited 42.pth observation does not replay")
                pruned, _ = compose(grid, actions, 1., ("Prune",))
                write_grid(prune_path, pruned)
            finally:
                torch.set_num_threads(threads)
                np.random.set_state(random_state)
        else:
            pruned = read_vertices(prune_path)[0]
        env.v = q
        # FastEnvironment.prepare reads this same result again by canonical input hash.
        row = env.encode(pruned)
        low, logits = row["actual"]["low"], row["actual"]["logits"]
        n0, n1 = len(pruned), len(unique_rows(pruned.astype(np.int64) // 2))
        x2 = np.load(low)
        x = context_features(x2, n0, n1, q, grid, np.load(logits)["logits"])
        x[0] = np.log(q / env.entry["nearest_median"])
        return dict(context=x, grid=str(grid_path), prune_path=str(prune_path),
                    baseline=base, prune=row, low=low, logits=logits,
                    n0=n0, n1=n1, n2=len(x2))

    def environment(self, name):
        env = self.envs.get(self.records[name])
        if not hasattr(env, "observer_context"):
            env.observer_context = {
                row["voxel_size"]: row["actual"]["native_context"] for row in env.frame.base
            }
        env.frame.base = self.native_curve(name)
        env.ready = True
        # Only the unedited RD observations are imported. The first-stage edited
        # grid is generated by the actual 42.pth Forward in this experiment.
        env.frame.inputs = lambda q: self.observation(env, q)
        return env

    def state_from(self, name, q, seed, root, anchor):
        return State(name, self.records[name], q, dict(anchor=anchor, root=root),
                     self.native_curve(name), seed)
