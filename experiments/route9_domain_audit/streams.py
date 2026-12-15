"""既存Nativeの物理SOPA階層と最細段の確率を分けて診断する。"""

import struct
from pathlib import Path

import numpy as np

from models.utils.pointcloud.autonomous_context_arrays import RowIndex


def segments(path):
    packet = Path(path).read_bytes()
    count = struct.unpack_from("<I", packet)[0]
    if count < 1 or 4 * (count + 1) > len(packet):
        raise ValueError("Native SOPAの階層ヘッダーが不正")
    lengths = tuple(struct.unpack_from(f"<{count}I", packet, 4))
    if sum(lengths) + 4 * (count + 1) != len(packet):
        raise ValueError("SOPA階層の長さが実ファイルと一致しない")
    # Nativeは最細階層から書き、末尾に最粗座標を置く。
    return dict(
        header_bits=32 * (count + 1),
        levels_bits=[8 * v for v in lengths[:-1]],
        coarse_coordinates_bits=8 * lengths[-1],
    )


def describe(row):
    actual = row["actual"]
    path = actual["streams"][0]
    layer = segments(path)
    side = 8 * Path(actual["streams"][1]).stat().st_size
    if (
        layer["header_bits"]
        + sum(layer["levels_bits"])
        + layer["coarse_coordinates_bits"]
        + side
        != row["bits"]
    ):
        raise ValueError("SOPA層とsideを合算した物理bitsの不一致")
    with np.load(actual["native_context"]) as data:
        x = data["coords"]
        p = data["probability"].astype(np.float64)
    # 浮動小数の確率による診断値であり、物理bitsや整数CDF NLLとは別に保存する。
    x2 = np.load(actual["low"])[:, 1:]
    if len(x):
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        occupied = RowIndex(x2).find(x) >= 0
        if int(occupied.sum()) != row["n2"]:
            raise ValueError("SOPA最細段とX2占有が不一致")
        occupied_cost = float(-np.log2(p[occupied]).sum())
        empty_cost = float(-np.log2(1.0 - p[~occupied]).sum())
    else:
        occupied_cost, empty_cost = None, None
    return dict(
        **layer,
        side_bits=side,
        total_bits=row["bits"],
        n2=row["n2"],
        n0=row["n0"],
        n1=row["n1"],
        finest_symbols=len(x),
        finest_float_nll_occupied=occupied_cost,
        finest_float_nll_empty=empty_cost,
        arithmetic_symbols=actual["arithmetic_decoded_symbols"],
    )
