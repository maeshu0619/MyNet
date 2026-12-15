"""既定推論のstream・復号点群・MPEG指標と保護資産を照合する。"""

import argparse
from pathlib import Path

from experiments.route9.cached_metric import CachedMetric
from experiments.route9.run import atomic_json
from experiments.route9_best.release import EVIDENCE, LOG, verified_selector
from experiments.route9_joint.common import read_json
from experiments.route9_online.foundation import Foundation
from experiments.route8.adapter import Reference
from utils.bdrate.io import sha256


def verify(run):
    baseline_path = EVIDENCE / "fixed/8i_loot_loot_vox10_1195_04cb1da9/q_1.75.json"
    ref = read_json(baseline_path)["final"]
    result = read_json(run / "update0/result.json")
    checkpoint = verified_selector()
    assert result["checkpoint_sha256"] == sha256(checkpoint)
    assert result["bits"] == ref["bits"]
    streams = {}
    for name, p, r in zip(
        ("main", "side", "decoded"),
        (*result["actual"]["streams"], result["actual"]["decoded_path"]),
        (*ref["actual"]["streams"], ref["actual"]["decoded_path"]),
    ):
        streams[name] = sha256(p)
        assert streams[name] == sha256(r), name
    f = Foundation(run / "update0_run")
    roster = [
        r for r in f.groups["fixed"] if r["entry"]["id"] == baseline_path.parent.name
    ]
    assert len(roster) == 1
    r = roster[0]
    reference = Reference(r["entry"], run / "update0_reference")
    reference.prepare(quality=True)
    metric = CachedMetric(reference, r["entry"], run / "update0_metric_inputs", 2)
    measured = metric.evaluate(result["actual"]["decoded_path"], run / "update0_metric")
    assert measured["normals_sha256"] == ref["normals_sha256"]
    for k in ("d1_psnr", "d2_psnr", "d1_mse", "d2_mse"):
        assert measured[k] == ref[k], (k, measured[k], ref[k])
    atomic_json(
        run / "update0_verified.json",
        dict(
            bits=result["bits"],
            hashes=streams,
            metrics={
                k: measured[k] for k in ("d1_psnr", "d2_psnr", "d1_mse", "d2_mse")
            },
            reference=str(baseline_path),
            checkpoint_sha256=sha256(checkpoint),
        ),
    )
    manifest = read_json(run / "protection_before.json")
    mismatched = []
    for file, expected in manifest.items():
        if not Path(file).is_file() or sha256(file) != expected:
            mismatched.append(file)
    atomic_json(
        run / "protection_after.json",
        dict(checked=len(manifest), mismatched=mismatched),
    )
    if mismatched:
        raise ValueError(f"保護資産に差分: {mismatched}")
    replay = read_json(LOG / "route9_best_20261215/release_replay/verified.json")
    assert replay["points"] == 72 and replay["checkpoint_sha256"] == sha256(checkpoint)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    verify(p.parse_args().run)


if __name__ == "__main__":
    main()
