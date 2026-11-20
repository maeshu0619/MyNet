"""Recompute raw context features of deterministic, previously encoded pilots.

Reuses immutable measured labels and verifies every old paired feature. No new
codec measurement is claimed. Original result files are never overwritten.
"""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_patch_actual import proposal
from models.modules.conditional_plan_value import PairedStateFeatures
from models.modules.conditional_patch_policy import packed
from models.utils.pointcloud.conditional_patch_geometry import compile_patch
from utils.bdrate.io import read_vertices


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    path = opt.pilot / "regression_samples.npz"
    with np.load(path, allow_pickle=False) as data:
        old = data["paired"]
        targets = data["targets"]
        legacy = data["legacy"]
        identities = json.loads(str(data["identities"]))
    builder = PairedStateFeatures()
    features = []
    max_error = 0.0
    frame = None
    for i, identity in enumerate(identities):
        if frame != identity["frame"]:
            frame = identity["frame"]
            points = read_vertices(frame)[0].astype(np.float32)
            source = torch.tensor(points.T.copy()).unsqueeze(0)
            plans = {}
            for width in sorted({int(r["width"]) for r in identities}):
                edited, _ = proposal(points, width, max(int(len(points) * 0.002), 1), 7)
                removed = points[~np.isin(packed(points), packed(edited))].astype(np.int64)
                added = edited[~np.isin(packed(edited), packed(points))].astype(np.int64)
                primitives = compile_patch(removed, added)
                candidates = []
                for operation, items in primitives.items():
                    for item in items:
                        remove = (
                            [list(item[0])]
                            if operation == "Adjust"
                            else ([list(item)] if operation == "Prune" else [])
                        )
                        add = (
                            [list(item[1])]
                            if operation == "Adjust"
                            else ([list(item)] if operation == "Add" else [])
                        )
                        candidates.append(
                            dict(operation=operation, remove_coords=remove, add_coords=add)
                        )
                plans[width] = (
                    torch.tensor(edited.T.copy()).unsqueeze(0),
                    dict(
                        selected_counts={op: len(items) for op, items in primitives.items()},
                        single_plan_shadow_teacher=dict(candidates=candidates),
                    ),
                )
        args = SimpleNamespace(
            sparsepcgc_scale_ae=int(identity["ae"]),
            sparsepcgc_scale_sr=int(identity["sr"]),
            sparsepcgc_voxel_size=1.0,
            _autonomous_native_context_path=str(
                opt.pilot / (Path(frame).stem + "_ae%d_sr%d.npz" % (identity["ae"], identity["sr"]))
            ),
        )
        edited, debug = plans[int(identity["width"])]
        value = builder(source, edited, debug, args).numpy()[0]
        # These entries are the unchanged 119-dimensional predecessor schema.
        recovered = np.r_[value[:112], value[-7:]]
        error = float(np.abs(recovered - old[i]).max())
        max_error = max(max_error, error)
        if error > 1e-6:
            raise ValueError("Deterministic pilot reconstruction changed old paired features")
        features.append(value)
    np.savez_compressed(
        opt.out / "regression_samples.npz",
        paired=np.asarray(features),
        targets=targets,
        legacy=legacy,
        identities=json.dumps(identities),
    )
    (opt.out / "provenance.json").write_text(
        json.dumps(
            dict(
                source=str(path),
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                rows=len(features),
                old_feature_max_absolute_error=max_error,
                actual_codec_calls=0,
                labels_unchanged=True,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
