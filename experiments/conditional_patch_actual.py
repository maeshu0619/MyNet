"""Finite independent actual-codec patch pilot; no training-state writes."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def proposal(points, width, cap, seed):
    from models.utils.pointcloud.conditional_patch_geometry import compile_patch, apply_compiled

    rng = np.random.RandomState(seed)
    points = np.unique(points, axis=0)
    occupied = set(map(tuple, points))
    used = dict(Add=0, Prune=0, Adjust=0)
    limits = {op: cap for op in used}
    lower, upper = points.min(0), points.max(0)
    for index in rng.permutation(len(points))[: max(cap * 8, 128)]:
        source = points[index]
        if width == 1:
            target = source + rng.randint(-1, 2, 3)
            if (target <= lower).any() or (target >= upper).any():
                continue
            plan = compile_patch([tuple(source)], [tuple(target)])
        else:
            origin = source // 2 * 2
            side = max(width // 2, 2)
            size = np.array([width, side, side])
            before = [tuple(origin + v) for v in np.ndindex(*size) if tuple(origin + v) in occupied]
            if len(before) < 2:
                continue
            # Shift a jointly chosen occupancy one voxel on a random axis.
            axis = int(rng.randint(3))
            offset = np.eye(3, dtype=int)[axis] * int(rng.choice([-1, 1]))
            after = [tuple(np.asarray(p) + offset) for p in before]
            if any((np.asarray(p) <= lower).any() or (np.asarray(p) >= upper).any() for p in after):
                continue
            plan = compile_patch(before, after)
        apply_compiled(occupied, plan, limits, used)
        if sum(used.values()) >= cap - (1 if width == 1 else 16):
            break
    return np.asarray(sorted(occupied), dtype=np.float32), used


def main():
    import faulthandler

    faulthandler.dump_traceback_later(30, repeat=True)
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--frames",
        nargs="+",
        default=["/data/maejima/data/ground/8i/longdress/longdress_vox10_1051.ply"],
    )
    parser.add_argument(
        "--paired", action="store_true", help="Record actual paired/legacy regression features"
    )
    parser.add_argument("--widths", nargs="+", type=int, default=[1, 2, 4])
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    from models.utils.config.args import parse_pugan_args
    import argparse as ap

    sys.argv = [
        "experiment",
        "--test_route",
        "true",
        "--dataname",
        "8i",
        "--mail_notify",
        "false",
        "--sparsepcgc_tmp_dir",
        str(opt.out / "tmp"),
    ]
    args = parse_pugan_args(ap.ArgumentParser(), "20261120", "patch_pilot")
    print("Pilot configuration ready", flush=True)
    from models.utils.training.compression_conditions import set_condition, SPARSE_CONDITIONS
    from models.utils.loss.actual_encoder import _SparsePCGCActualEncoder
    from utils.bdrate.io import read_vertices

    encoder = _SparsePCGCActualEncoder(args)
    records = []
    feature_rows = []
    legacy_rows = []
    targets = []
    identities = []
    if opt.paired:
        from models.modules.conditional_plan_value import PairedStateFeatures
        from models.utils.loss.loss import Loss
        from models.utils.loss.exact_geometry_reference import ExactGeometryReference

        builder = PairedStateFeatures()
        feature_loss = Loss(args, "independent_patch_calibration", None)
    try:
        for frame in opt.frames:
            args._current_input_file = frame
            points = read_vertices(frame)[0].astype(np.float32)
            print("Read frame", frame, len(points), flush=True)
            cap = max(int(len(points) * 0.002), 1)
            if opt.paired:
                geometry_reference = ExactGeometryReference(points)
                source_tensor = torch.from_numpy(points.T.copy()).unsqueeze(0)
            plans = {}
            for w in opt.widths:
                plans[str(w)] = proposal(points, w, cap, 7)
                print("Prepared width", w, plans[str(w)][1], flush=True)
            for ae, sr in SPARSE_CONDITIONS:
                set_condition(args, dict(scale_ae=ae, scale_sr=sr, voxel_size=1.0))
                if opt.paired:
                    from models.utils.pointcloud.autonomous_context_proposals import (
                        canonical_voxel_sha,
                    )

                    path = opt.out / (Path(frame).stem + "_ae%d_sr%d.npz" % (ae, sr))
                    args._native_codec_context_output = str(path)
                    args._native_codec_context_metadata = dict(
                        schema="native_cdf_context_v1",
                        input_voxel_sha256=canonical_voxel_sha(points.astype(np.int64)),
                        scale=2 ** (ae + sr),
                        codec_fingerprint=encoder._codec_cache_fingerprint(),
                    )
                baseline = encoder.encode_bits(torch.from_numpy(points.T.copy()))
                if opt.paired:
                    args._native_codec_context_output = ""
                    args._autonomous_native_context_path = str(path)
                for width, (edited, counts) in plans.items():
                    start = time.perf_counter()
                    result = encoder.encode_bits(torch.from_numpy(edited.T.copy()))
                    row = dict(
                        frame=frame,
                        ae=ae,
                        sr=sr,
                        width=int(width),
                        counts=counts,
                        cap=cap,
                        input_points=len(points),
                        actual_percent=100 * (result["bit"] / baseline["bit"] - 1),
                        baseline_bits=baseline["bit"],
                        mine_bits=result["bit"],
                        baseline_d1=baseline["sparsepcgc_decoded_d1_mse"],
                        d1=result["sparsepcgc_decoded_d1_mse"],
                        baseline_chamfer=baseline["sparsepcgc_decoded_chamfer"],
                        baseline_max_distance=baseline["sparsepcgc_decoded_max_distance"],
                        chamfer=result["sparsepcgc_decoded_chamfer"],
                        max_distance=result["sparsepcgc_decoded_max_distance"],
                        quality_nondegraded=result["sparsepcgc_decoded_d1_mse"]
                        <= baseline["sparsepcgc_decoded_d1_mse"],
                        seconds=time.perf_counter() - start,
                    )
                    records.append(row)
                    if opt.paired:
                        from models.modules.conditional_patch_policy import packed
                        from models.utils.pointcloud.conditional_patch_geometry import compile_patch

                        oldkeys, newkeys = packed(points), packed(edited)
                        removed = points[~np.isin(oldkeys, newkeys)].astype(np.int64)
                        added = edited[~np.isin(newkeys, oldkeys)].astype(np.int64)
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
                        debug = dict(
                            selected_counts={op: len(items) for op, items in primitives.items()},
                            single_plan_shadow_teacher=dict(candidates=candidates),
                        )
                        edited_tensor = torch.from_numpy(edited.T.copy()).unsqueeze(0)
                        paired = builder(source_tensor, edited_tensor, debug, args)
                        legacy = feature_loss._build_soft_compression_features(
                            args, edited_tensor, source_tensor, None
                        )
                        geometry = geometry_reference.measure(edited)["chamfer"]
                        target = [
                            100 * (result[key] - baseline[key]) / baseline["bit"]
                            for key in (
                                "sparsepcgc_sopa_main_bits",
                                "sparsepcgc_slne_bits",
                                "sparsepcgc_wrapper_bits",
                            )
                        ]
                        target.extend(
                            [
                                150 * geometry,
                                100
                                * (
                                    result["sparsepcgc_decoded_d1_mse"]
                                    / baseline["sparsepcgc_decoded_d1_mse"]
                                    - 1
                                ),
                            ]
                        )
                        feature_rows.append(paired.numpy()[0])
                        legacy_rows.append(legacy.numpy()[0])
                        targets.append(target)
                        identities.append(dict(frame=frame, ae=ae, sr=sr, width=width))
                    with (opt.out / "actual.jsonl").open("a") as f:
                        f.write(json.dumps(row) + "\n")
                    print(json.dumps(row), flush=True)
    finally:
        encoder.close()
    (opt.out / "completed.json").write_text(
        json.dumps(
            dict(
                records=len(records),
                conclusion="Finite random pilot, not an oracle upper bound or learned-policy result",
            )
        )
    )
    if opt.paired:
        np.savez_compressed(
            opt.out / "regression_samples.npz",
            paired=np.asarray(feature_rows),
            legacy=np.asarray(legacy_rows),
            targets=np.asarray(targets),
            identities=json.dumps(identities),
        )
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
