"""既測定の復号座標でSR後の代理品質を調べる。Actual品質は照合にだけ使う。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

from experiments.route9.run import atomic_json
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded, reference_surface
from experiments.route9_joint.common import read_json

from .run import get_grid


class ProxySurface:
    def __init__(self, points):
        self.points = points
        self.tree = cKDTree(points)
        _, self.normal = reference_surface(points, self.tree)

    def errors(self, reconstruction):
        f, ix = cKDTree(reconstruction).query(self.points, workers=2)
        b, iy = self.tree.query(reconstruction, workers=2)
        f_normal = ((self.points - reconstruction[ix]) * self.normal).sum(axis=1)
        b_normal = ((reconstruction - self.points[iy]) * self.normal[iy]).sum(axis=1)
        return np.array(
            [f.dot(f), b.dot(b), f_normal.dot(f_normal), b_normal.dot(b_normal)]
        ) / [len(f), len(b), len(f), len(b)]


def evidence(folder):
    info = read_json(folder / "baseline.json")
    base = info["anchor"]
    q = base["voxel_size"]
    cloud = (get_grid(info["root"]) + np.array(signature(base)["origin"])) * q
    geometry = ProxySurface(cloud)
    errors = geometry.errors(decoded(base))
    rows = []
    for method in ("random", "coverage", "joint"):
        path = folder / (method + ".json")
        if not path.is_file():
            continue
        value = read_json(path)
        row = value["row"]
        estimate = geometry.errors(decoded(row))
        ideal_rate = sum(
            value["layers"]["finest_float_nll_" + key]
            - value["anchor_layers"]["finest_float_nll_" + key]
            for key in ("occupied", "empty")
        )
        ref, test = errors.reshape(2, 2).max(axis=1), estimate.reshape(2, 2).max(axis=1)
        rows.append(
            dict(
                method=method,
                frame=folder.parent.name,
                q=q,
                partition=value["partition"],
                preview_axes=estimate.tolist(),
                anchor_axes=errors.tolist(),
                proxy_mse_delta=(test - ref).tolist(),
                proxy_psnr_delta=(
                    10 * np.log10(np.maximum(ref, 1e-12) / np.maximum(test, 1e-12))
                ).tolist(),
                recomputed_float_nll_delta=ideal_rate,
                anchor_n2=base["n2"],
                bit_delta=row["bits"] - base["bits"],
                observed_psnr_delta=[
                    row[m + "_psnr"] - base[m + "_psnr"] for m in ("d1", "d2")
                ],
                observed_lograte=value["axes"],
            )
        )
    # 候補の両近似指標とNLLが全て好転する時だけ、悪い軸の近似品質利得で選ぶ。
    options = [
        r
        for r in rows
        if r["recomputed_float_nll_delta"] <= 0 and min(r["proxy_psnr_delta"]) > 0
    ]
    rank = lambda r: min(r["proxy_psnr_delta"])
    chosen = max(options, key=rank, default=None)
    actual = [r for r in rows if r["observed_lograte"] is not None]
    return dict(
        candidates=rows,
        selected=chosen,
        oracle_worst_lograte=min([0.0] + [max(r["observed_lograte"]) for r in actual]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    args = p.parse_args()
    outcomes = []
    for f in sorted(args.run.glob("cases/*/*/joint.json")):
        outcomes.append(evidence(f.parent))
    records = [r for case in outcomes for r in case["candidates"]]
    if not records:
        raise ValueError("診断用候補がありません")
    # 各状態の平均を引き、系列の平均的な差を順位精度に混ぜない。
    pairs = []
    for case in outcomes:
        x = np.array(
            [
                [*r["proxy_psnr_delta"], *r["observed_psnr_delta"]]
                for r in case["candidates"]
            ]
        )
        pairs.extend(x - x.mean(axis=0))
    a = np.asarray(pairs, dtype=float)
    rho = [float(spearmanr(a[:, j], a[:, j + 2])[0]) for j in range(2)]
    rho = [v if np.isfinite(v) else None for v in rho]
    atomic_json(
        args.run / "proxy_audit.json", dict(conditions=outcomes, correlation=rho)
    )


if __name__ == "__main__":
    main()
