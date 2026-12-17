"""採択点の符号量差を整数CDFと8段の物理payloadに分ける。"""

import argparse
from pathlib import Path
import struct

import numpy as np

from experiments.route9.run import atomic_json
from experiments.route9_joint.common import read_json
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

OCTANTS = (0, 7, 1, 6, 5, 2, 3, 4)


def payload(path):
    raw = Path(path).read_bytes()
    n = struct.unpack_from("<I", raw)[0]
    first = struct.unpack_from("<I", raw, 4)[0]
    layer = raw[4 * (n + 1) : 4 * (n + 1) + first]
    stages = struct.unpack_from("<I", layer)[0]
    if stages != 8:
        raise ValueError("8段SOPAのCodec契約が変化")
    lengths = np.array(struct.unpack_from("<8I", layer, 4), dtype=np.int64)
    if lengths.sum() + 36 != len(layer):
        raise ValueError("最細階層とサブstream長が不一致")
    return 8 * lengths


def predict(data):
    coords, probability = data["coords"], data["probs"].astype(np.float32)
    occupied = RowIndex(data["ordered"][:, 1:]).find(coords) >= 0
    if int(occupied.sum()) != len(data["ordered"]):
        raise ValueError("Native順X2とSOPA候補集合が不一致")
    # Native torchacのfloat32 CDF変換と同じround-to-evenと単調化。
    split = np.rint((1 - probability) * np.float32(65534)).astype(np.int64) + 1
    width = np.where(occupied, 65536 - split, split)
    nll = -np.log2(width / 65536)
    stage = (coords % 2) @ np.array([1, 2, 4])
    return np.array([nll[stage == i].sum() for i in OCTANTS])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    rows = []
    for k in ("formal", "external"):
        for path in sorted((args.run / k).glob("*/*/*/result.json")):
            result = read_json(path)
            mode = result["mode"]
            if not mode:
                continue
            data = [
                np.load(path.parent / (name + "_context.npz")) for name in ("old", mode)
            ]
            integer = predict(data[1]) - predict(data[0])
            physical = payload(result["final"]["actual"]["streams"][0]) - payload(
                result["anchor"]["actual"]["streams"][0]
            )
            if physical.sum() != result["final"]["bits"] - result["anchor"]["bits"]:
                raise ValueError("総物理bits差が最細の占有payload差に一致しない")
            rows.append(
                dict(
                    group=path.parent.parent.parent.name,
                    frame=path.parent.parent.name,
                    q=float(path.parent.name),
                    mode=mode,
                    stage_payload_delta_bits=physical.tolist(),
                    stage_integer_cdf_nll_delta=integer.tolist(),
                    integer_cdf_nll_delta=float(integer.sum()),
                    float_nll_delta=float(
                        data[1]["levels_nll"][0].sum() - data[0]["levels_nll"][0].sum()
                    ),
                    physical_delta=int(physical.sum()),
                )
            )
    atomic_json(args.run / "rate_error.json", rows)


if __name__ == "__main__":
    main()
