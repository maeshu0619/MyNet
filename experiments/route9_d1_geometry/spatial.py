"""D1を構成する二方向の距離と、編集周辺の被覆・表面形状を計算する。"""

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows


def sq_nearest(tree, xyz):
    d, i = tree.query(xyz, workers=2)
    return d * d, i


def surface(points, query, k=16, tree=None):
    """近傍PCAから接平面、空いている角度、近傍半径を計算する。"""
    tree = cKDTree(points) if tree is None else tree
    distance, index = tree.query(query, k=min(k, len(points)), workers=2)
    offsets = points[index] - query[:, None, :]
    centered = offsets - offsets.mean(axis=1, keepdims=True)
    values, vectors = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)
    projected = offsets @ vectors[:, :, 1:]
    angles = np.arctan2(projected[:, :, 1], projected[:, :, 0])
    # 中央点と法線方向にある点は角度を持たない。
    missing = np.linalg.norm(projected, axis=2) < 1e-7
    angles[missing] = np.inf
    angles.sort(axis=1)
    n = (~missing).sum(axis=1)
    last = angles[np.arange(len(query)), np.maximum(n - 1, 0)]
    with np.errstate(invalid="ignore"):
        gaps = np.diff(angles, axis=1)
        gaps[~np.isfinite(gaps)] = 0.0
        gap = np.maximum(np.max(gaps, axis=1), angles[:, 0] + 2 * np.pi - last)
    valid = (n >= 4) & (values[:, 1] > 0.08 * values[:, 2])
    gap[~valid] = np.nan
    return dict(
        gap=gap,
        normal=vectors[:, :, 0],
        tangents=vectors[:, :, 1:],
        radius=distance[:, -1],
        thickness=values[:, 0] / np.maximum(1e-9, values.sum(1)),
    )


def mean(x):
    return float(np.mean(x)) if len(x) else 0.0


def changes(before, after, omega=0.0):
    d = after - before
    # 距離の同値に浮動小数点の丸めを含めない。
    inc, dec = d > 1e-8, d < -1e-8
    return dict(
        gain=float(-np.minimum(0.0, d).sum()),
        damage=float(np.maximum(0.0, d).sum()),
        up=int(inc.sum()),
        down=int(dec.sum()),
        count=len(d),
        opened=int(((before <= omega) & (after > omega)).sum()),
        closed=int(((before > omega) & (after <= omega)).sum()),
    )


def bins(points, q, origin):
    return np.floor((points / q - origin) / 4).astype(np.int64)


def patch_damage(query, delta, q, origin):
    """1 X2セルごとの正負の寄与を保持して、平均が隠す局所悪化を測る。"""
    patch, index = unique_rows(bins(query, q, origin), return_inverse=True)
    increase = np.bincount(index, weights=np.maximum(delta, 0.0), minlength=len(patch))
    decrease = np.bincount(index, weights=np.maximum(-delta, 0.0), minlength=len(patch))
    return patch, increase, decrease


def patch_summary(increase, decrease):
    up = np.flatnonzero(increase > 1e-8)
    net = increase - decrease
    damaged = np.flatnonzero(net > 1e-8)
    top = max(1, int(np.ceil(0.10 * len(up))))
    heavy = np.sort(increase[up])[-top:].sum()
    return dict(
        touched=int(np.count_nonzero(increase + decrease > 1e-8)),
        damaged=len(damaged),
        gross_top10_share=float(heavy / increase.sum()) if len(up) else 0.0,
        worst_patch_mass=float(net.max(initial=0.0)),
    )


def balanced_steps(info, q):
    """凍結Planの接平面上で近傍サンプルをずらす。"""
    u, v = info["tangents"].transpose(2, 0, 1)
    # 投影近傍の半分が空いている点は面補間が外挿になるため動かさない。
    usable = (
        np.isfinite(info["gap"])
        & (info["gap"] < np.pi * 0.75)
        & (info["thickness"] < 0.12)
    )
    r = np.minimum(q * 0.30, info["radius"] * 0.25) * usable
    return (u + v) * (r[:, None] / np.sqrt(2.0))


def coverage_features(reference, info, before_tree, after_tree, q, origin):
    # referenceはGTを含まず、標準Actorが作ったX0の固定サンプル。
    k = q * q
    s, _ = sq_nearest(before_tree, reference)
    t, _ = sq_nearest(after_tree, reference)
    delta = (t - s) / k
    boundary = np.isfinite(info["gap"]) & (info["gap"] >= np.deg2rad(135))
    interior = np.isfinite(info["gap"]) & ~boundary
    r = dict(
        coverage_net=mean(delta),
        coverage_positive=mean(np.maximum(delta, 0.0)),
        coverage_negative=mean(np.maximum(-delta, 0.0)),
        boundary_net=mean(delta[boundary]),
        interior_net=mean(delta[interior]),
    )
    for radius in (0.75, 1.0, 1.25):
        c = changes(s / k, t / k, radius * radius)
        r[f"hole_delta_{radius}"] = (c["opened"] - c["closed"]) / len(reference)
    _, inc, dec = patch_damage(reference, delta, q, origin)
    r.update(
        worst_patch=float((inc - dec).max(initial=0.0) / len(reference)),
        uncovered_cells=float(np.count_nonzero(inc > dec + 1e-8) / len(inc)),
    )
    shifts = balanced_steps(info, q)
    interp_means = []
    for offset in (shifts, -shifts):
        ds, _ = sq_nearest(before_tree, reference + offset)
        dt, _ = sq_nearest(after_tree, reference + offset)
        interp_means.append((dt - ds) / k)
    residual = np.mean(interp_means, axis=0)
    r.update(
        tangent_interp_net=mean(residual),
        tangent_interp_boundary=mean(residual[boundary]),
    )
    return r
