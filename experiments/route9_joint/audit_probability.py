import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from experiments.route9.curriculum import Curriculum
from experiments.route9.fast_environment import FastEnvironment, digest
from experiments.route9_refine.coverage import scored_candidates
from experiments.route9_refine.policy import SplitPolicy
from utils.bdrate.io import save_json
from .common import PREVIOUS, SOURCE, initialize, read_json


def factors(rows, names, family, amounts, leaves):
    if "Prune" not in names:
        return (0.0, 0.0, 0.0, 0.0)
    f = names.index("Prune")
    a_support = w_mass = 0.0
    for a, (indices, where) in enumerate(leaves[f]):
        mask = [
            i for i, j in enumerate(indices) if rows[j].get("layout") == "dispersed"
        ]
        if mask:
            weight = float(amounts[f].probs[a])
            a_support += weight
            w_mass += weight * float(where.probs[mask].sum())
    p = float(family.probs[f])
    return p, a_support, w_mass / a_support if a_support else 0.0, p * w_mass


def main(output):
    output.mkdir(parents=True, exist_ok=False)
    _, _, protocol = initialize()
    archived = PREVIOUS / "stratified"
    sources = {r["entry"]["source"]: r for r in protocol["train"]}
    worker = SimpleNamespace(
        contract=read_json(SOURCE / "native_contract.json")["contract"]
    )
    result = []
    model = SplitPolicy(None, True, True).eval()
    for path in sorted((archived / "steps").glob("*/measurement.json")):
        observation = read_json(path)
        saved = observation["rollouts"][0]
        before = torch.load(
            archived / "steps" / f"{observation['update']-1:06d}" / "checkpoint.pth",
            map_location="cpu",
        )
        config = before["config"]
        model.load_state_dict(before["model"])
        schedule = Curriculum(config)
        schedule.load(before["curriculum"])
        record = sources[saved["source"]]
        env = FastEnvironment(output / record["entry"]["id"], record, worker)
        env.encode = lambda x: read_json(
            env.global_root / str(env.v) / digest(x) / env.metric_key / "row.json"
        )
        try:
            env.prepare(saved["voxel"])
            env.transition(saved["actions"][0]["action"], root=True)
            with torch.no_grad():
                rows, _, names, family, amounts, leaves, _ = scored_candidates(
                    model, env, 1, config, schedule.settings(), 1024
                )
            p, a, w, joint = factors(rows, names, family, amounts, leaves)
            assert np.isclose(joint, saved["actions"][1]["stratum_mass"], atol=1e-7)
            result.append(
                dict(
                    step=observation["update"],
                    family=p,
                    amount_with_dispersion=a,
                    where_given_compatible_amount=w,
                    joint=joint,
                )
            )
            print(result[-1], flush=True)
        finally:
            env.close()
    save_json(output / "summary.json", result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
