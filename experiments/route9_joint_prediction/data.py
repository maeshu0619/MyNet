"""Actual教師と推論特徴を別の配列として読み込む。"""

from pathlib import Path

import numpy as np

from experiments.route9_d1_geometry.measure import SOURCE, tables
from experiments.route9_joint.common import read_json

from .collect import ARCHIVE

# 基準MSEの予測には候補を変えても一定の文脈だけを使う。
CONTEXT = ("log_q", "n0_n1", "n1_n2", "proxy_asymmetry")
BASE_DELTA = (
    "n0_delta",
    "n1_delta",
    "coverage_net",
    "proxy_reverse",
    "proxy_symmetric",
)
LOCAL_DELTA = (
    "coverage_positive",
    "coverage_negative",
    "hole_delta_0.75",
    "hole_delta_1.0",
    "hole_delta_1.25",
    "worst_patch",
    "uncovered_cells",
    "boundary_net",
    "interior_net",
    "tangent_interp_net",
    "tangent_interp_boundary",
)


def archive():
    rows = list(tables(ARCHIVE))
    if len(rows) != 160:
        raise ValueError("凍結した160候補の教師が揃っていない")
    for row in rows:
        k, c = row["key"], row["causal"]
        folder = SOURCE / k["cohort"] / "cases" / k["frame"] / str(k["width"])
        b = read_json(folder / "base.json")["row"]
        a = read_json(folder / f"{k['a']:+d},{k['b']:+d}.json")["row"]
        row["label"] = dict(
            d1_forward_before=c["base_forward"],
            d1_reverse_before=c["base_reverse"],
            d1_forward_after=c["forward"],
            d1_reverse_after=c["reverse"],
            d2_before=b["d2_mse"],
            d2_after=a["d2_mse"],
            rd=[row["label"]["delta_d1"], row["label"]["delta_d2"]],
            bits=a["bits"],
            base_bits=b["bits"],
        )
    return rows


def live(run):
    return [
        r
        for p in sorted((Path(run) / "cases").glob("*/*/measurements.json"))
        for r in read_json(p)
    ]


def arrays(rows, geometry):
    features = [{**r["features"]["basic"], **r["features"]["spatial"]} for r in rows]
    names = BASE_DELTA + LOCAL_DELTA if geometry else BASE_DELTA
    shape = np.asarray([[x[k] for k in CONTEXT] for x in features], dtype=np.float32)
    action = np.asarray([[x[k] for k in names] for x in features], dtype=np.float32)
    return shape, action


def labels(rows):
    widths = np.asarray([r["key"]["width"] for r in rows])[:, None]
    values = (
        np.asarray(
            [
                [
                    r["label"][k]
                    for k in (
                        "d1_forward_before",
                        "d1_reverse_before",
                        "d2_before",
                        "d1_forward_after",
                        "d1_reverse_after",
                        "d2_after",
                    )
                ]
                for r in rows
            ]
        )
        / widths ** 2
    )
    if not np.all(values > 0) or any(
        r["label"]["bits"] != r["label"]["base_bits"] for r in rows
    ):
        raise ValueError("正のMSEと固定bitsのcount候補だけに対応")
    return values.astype(np.float32)


def state(r):
    k = r["key"]
    return k["cohort"], k["frame"], k["width"]


def group_indices(rows):
    by_key = {}
    for i, row in enumerate(rows):
        by_key.setdefault(state(row), []).append(i)
    return list(by_key.values())
