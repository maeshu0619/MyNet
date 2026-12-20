"""Read-only baseline evidence and an independent integer-edit replay audit."""

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.route8.adapter import Reference, physical_record
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_worker import FastWorker
from experiments.route9_best.release import LOG
from experiments.route9_online.evaluate import baseline_rows
from experiments.route9_precision.plan import DEVELOPMENT_FRAMES
from utils.bdrate.io import read_vertices, sha256, write_geometry


REFERENCE = LOG / "route10_20261218"
COHORT = LOG / "route9_allseries_20261218"


def formal_records():
    manifest = json.loads((REFERENCE / "frozen_candidate/manifest.json").read_text())
    protocol = Path(manifest["source"]).parent / "protected/protocol.json"
    p = json.loads(protocol.read_text())
    records = {
        "fixed": p["validation"],
        "development": [p["train"][i] for i in DEVELOPMENT_FRAMES],
    }
    return {group: {row["entry"]["id"]: row for row in rows}
            for group, rows in records.items()}


def difference(before, after):
    groups, ids = unique_rows(np.concatenate((before, after)), return_inverse=True)
    left, right = ids[:len(before)], ids[len(before):]
    remove = groups[np.setdiff1d(left, right)]
    add = groups[np.setdiff1d(right, left)]
    edited = unique_rows(np.concatenate((groups[np.intersect1d(left, right)], add)))
    if not np.array_equal(edited, unique_rows(after)):
        raise ValueError("Composed integer edit differs from the recorded output")
    return remove, add, edited


def grid(row, record=None, original=None):
    if row.get("grid"):
        return read_vertices(row["grid"])[0].astype(np.int64)
    entry = record["entry"]
    if original is None:
        original = read_vertices(entry["source"])[0]
    return Reference(entry, record["folder"]).grid(original, row["voxel_size"])


def audit(output, actual):
    output.mkdir(parents=True, exist_ok=False)
    cases = formal_records()
    worker = FastWorker(output / "worker", backend="cpu", threads=2) if actual else None
    rows = []
    try:
        for group, records in cases.items():
            for i, (name, record) in enumerate(records.items()):
                original = None
                for base in baseline_rows(record):
                    q = base["voxel_size"]
                    ref = REFERENCE / f"final_{group}/points/{group}/{name}/{q}/network/result.json"
                    old = json.loads(ref.read_text())["row"]
                    if not base.get("grid") and original is None:
                        original = read_vertices(record["entry"]["source"])[0]
                    x, y = grid(base, record, original), grid(old)
                    remove, add, edited = difference(x, y)
                    row = dict(group=group, frame=name, q=q, remove=len(remove), add=len(add),
                               bits=old["bits"], integer_equal=True)
                    if worker and i == 0 and q == {"fixed": 1.25, "development": 3.0}[group]:
                        work = output / group
                        work.mkdir()
                        path = work / "composed.ply"
                        write_geometry(path, edited)
                        result = worker.request("encode", work / "codec", source=str(path), voxel=q)
                        encoded = physical_record(result, record["entry"], work / "physical")
                        points = read_vertices(encoded["decoded_path"])[0]
                        saved = read_vertices(old["actual"]["decoded_path"])[0]
                        row.update(
                            actual_bits=encoded["bits"], actual_bits_equal=encoded["bits"] == old["bits"],
                            decoded_equal=np.array_equal(unique_rows(points), unique_rows(saved)),
                            streams_equal=[sha256(a) == sha256(b) for a, b in zip(encoded["streams"], old["actual"]["streams"])],
                        )
                    rows.append(row)
                    print(group, name, q, row.get("actual_bits_equal", ""), flush=True)
    finally:
        if worker:
            worker.close()
    (output / "audit.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--actual", action="store_true")
    args = parser.parse_args()
    audit(args.output, args.actual)
