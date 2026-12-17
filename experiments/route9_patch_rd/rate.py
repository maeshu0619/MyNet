"""Nativeの算術符号器から出力列を省き、区間更新だけで物理長を数える。"""

import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np

MASK = (1 << 32) - 1
OCTANTS = (0, 7, 1, 6, 5, 2, 3, 4)
SIDE_BITS = 8 * (struct.calcsize("<8sBId3dIQ") + 16)


def stage_bits(probability, occupancy):
    # torchacが使う二値CDFのfloat32丸めと16-bit単調化。
    split = (
        np.rint((1 - probability.astype(np.float32)) * np.float32(65534)).astype(
            np.int64
        )
        + 1
    )
    lo, hi, emitted = 0, MASK, 2
    for m, present in zip(split.tolist(), occupancy.tolist()):
        span = hi - lo + 1
        hi, lo = (
            (lo - 1 + (span * (65536 if present else m) >> 16)) & MASK,
            (lo + (span * (m if present else 0) >> 16)) & MASK,
        )
        while True:
            if hi < 0x80000000 or lo >= 0x80000000:
                lo, hi = (lo << 1) & MASK, ((hi << 1) | 1) & MASK
            elif lo >= 0x40000000 and hi < 0xC0000000:
                lo, hi = (lo << 1) & 0x7FFFFFFF, ((hi << 1) | 0x80000001) & MASK
            else:
                break
            # 保留ビットも最後までに出る。最終処理の2ビットは先に計上済み。
            emitted += 1
    return (emitted + 7) // 8 * 8


def physical(path):
    raw = Path(path).read_bytes()
    count = struct.unpack_from("<I", raw)[0]
    lengths = struct.unpack_from(f"<{count}I", raw, 4)
    cursor = 4 * (count + 1)
    levels = []
    for n in lengths[:-1]:
        k = struct.unpack_from("<I", raw, cursor)[0]
        if k != 8:
            raise ValueError("8段SOPAの前提と不一致")
        v = struct.unpack_from("<8I", raw, cursor + 4)
        if 36 + sum(v) != n:
            raise ValueError("階層の物理長に不一致")
        levels.append([8 * x for x in v])
        cursor += n
    if cursor + lengths[-1] != len(raw):
        raise ValueError("最粗座標の物理長に不一致")
    return levels, lengths[-1] * 8


def cached(row):
    from models.utils.pointcloud.autonomous_context_arrays import RowIndex

    a = row["actual"]
    with np.load(a["native_context"]) as z:
        coords, p = z["coords"], z["probability"]
    occ = RowIndex(np.load(a["low"])[:, 1:]).find(coords) >= 0
    assert occ.sum() == row["n2"]
    ids = (coords % 2) @ np.array([1, 2, 4])
    return [stage_bits(p[ids == j], occ[ids == j]) for j in OCTANTS]


def recompute(coder, path):
    import torch
    from data_utils.sparse_tensor import sort_sparse_tensor, isin
    from experiments.route9_rd_explore.context_probe import observe

    up = coder.basic_coder.model.upsampler
    original = up.basic_module
    pack = coder.basic_coder.num2bits
    stages, coarse, elapsed = [], [], []

    def observe_stage(block, classifier, stage, out, expected):
        latest, cls = original(block, classifier, stage, out, expected)
        cls = sort_sparse_tensor(cls)
        p = torch.sigmoid(cls.F).cpu().numpy().reshape(-1)
        occupied = isin(cls.C, expected.C).cpu().numpy().astype(bool)
        start = time.perf_counter()
        stages.append(stage_bits(p, occupied))
        elapsed.append(time.perf_counter() - start)
        return latest, cls

    def record_coarse(coords):
        data = pack(coords)
        coarse.append(8 * len(data))
        return data

    up.basic_module = observe_stage
    coder.basic_coder.num2bits = record_coarse
    try:
        start = time.perf_counter()
        data = observe(coder, path)
        total = time.perf_counter() - start
    finally:
        up.basic_module = original
        coder.basic_coder.num2bits = pack
    if len(stages) % 8 or len(coarse) != 1:
        raise ValueError("8段・階層契約不一致")
    levels = np.asarray(stages, dtype=int).reshape(-1, 8)[::-1].tolist()
    predicted = (
        SIDE_BITS + coarse[0] + 32 * (len(levels) + 2) + 288 * len(levels) + sum(stages)
    )
    return dict(
        predicted_bits=predicted,
        coarse_bits=coarse[0],
        levels=levels,
        nll=float(np.asarray(data["levels_nll"]).sum()),
        cpu_seconds=total,
        count_seconds=sum(elapsed),
        gpu_bytes=0,
        native_order=data["ordered"],
    )


def main():
    import torch
    from experiments.route9_rd_explore.context_probe import load_codec

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(0)
    coder = load_codec()
    result = []
    for item in json.loads(a.plan.read_text()):
        row = item["row"]
        with torch.inference_mode():
            metric = recompute(coder, row["grid"])
        ordered = metric.pop("native_order")
        levels, coarse = physical(row["actual"]["streams"][0])
        correct = np.array_equal(ordered, np.load(row["actual"]["low"]))
        if (
            not correct
            or levels != metric["levels"]
            or coarse != metric["coarse_bits"]
            or row["bits"] != metric["predicted_bits"]
        ):
            raise ValueError(f"Nativeとの長さまたは順序が不一致: {row['grid']}")
        if item.get("save_order"):
            np.save(item["save_order"], ordered)
        result.append(
            dict(case=item["case"], mode=item["mode"], grid=row["grid"], **metric)
        )
        print(
            item["case"],
            item["mode"],
            metric["predicted_bits"],
            round(metric["cpu_seconds"], 3),
            flush=True,
        )
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
