"""保存済みActualを二方向のD1と局所幾何に分解する。"""

import argparse
import csv
from pathlib import Path
import re

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.run import atomic_json
from experiments.route9_best.release import LOG
from experiments.route9_count_joint.analyze import cases, grid
from experiments.route9_count_joint.features import structural
from experiments.route9_joint.common import read_json
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from utils.bdrate.io import sha256
from utils.compress.ply_io import read_ply_xyz

from .spatial import (
    changes,
    coverage_features,
    mean,
    patch_damage,
    patch_summary,
    sq_nearest,
    surface,
)

SOURCE = LOG / "route9_count_joint_20261215"
MPEG = re.compile(r"mse([12])\s+\(p2point\):\s*([-+\d.eE]+)")


def decoded(row):
    x = read_ply_xyz(row["actual"]["decoded_path"])
    return np.unique(x, axis=0)


def membership(source, target, q, origin):
    x = np.rint(source / q - origin).astype(np.int64)
    y = np.rint(target / q - origin).astype(np.int64)
    return RowIndex(x).find(y) >= 0


def check_mpeg(row, directional):
    value = max(directional)
    if not np.isclose(row["d1_mse"], value, rtol=6e-6, atol=1e-8):
        raise ValueError(f"D1 mseF不一致 {row['d1_mse']} {value}: {row['grid']}")
    path = Path(row["actual"]["streams"][0]).parents[2] / "metric/pc_error.stdout.txt"
    if not path.is_file():
        return False
    original = dict(MPEG.findall(path.read_text()))
    if len(original) != 2 or not np.allclose(
        directional, [float(original["1"]), float(original["2"])], rtol=6e-6, atol=1e-8
    ):
        raise ValueError(f"MPEG両方向の不一致: {path}")
    return True


def reference_surface(x, tree):
    gap, normals = [], []
    for start in range(0, len(x), 50000):
        chunk = surface(x, x[start : start + 50000], tree=tree)
        gap.append(chunk["gap"])
        normals.append(chunk["normal"])
    return np.concatenate(gap), np.concatenate(normals)


class GroundTruth:
    """GTを用いるのはD1の原因分析とラベルの照合だけ。"""

    def __init__(self, source, source_sha256):
        if sha256(source) != source_sha256:
            raise ValueError("Original GTのSHA-256が不一致")
        self.xyz = np.unique(read_ply_xyz(source), axis=0)
        self.tree = cKDTree(self.xyz)
        self.gaps, self.normals = reference_surface(self.xyz, self.tree)
        self.regions = {}
        for degrees in (120, 135, 150):
            finite = np.isfinite(self.gaps)
            rim = finite & (self.gaps >= np.deg2rad(degrees))
            self.regions[degrees] = (rim, finite & ~rim)

    def evaluate(self, baseline, candidate, after, before, trees, forward0, reverse0):
        q, origin = baseline["width"], baseline["signature"]["origin"]
        forward, _ = sq_nearest(trees[1], self.xyz)
        reverse, ids = sq_nearest(self.tree, after)
        baseline_reverse, ids0 = reverse0
        directional0 = [mean(forward0), mean(baseline_reverse)]
        directional = [mean(forward), mean(reverse)]
        verified = check_mpeg(candidate["row"], directional)
        forward_d, reverse_d = np.asarray(directional) - directional0
        diff = forward - forward0
        added = ~membership(before, after, q, origin)
        removed = ~membership(after, before, q, origin)
        # 平均値の分母が変わるので、基準平均からの偏差で新旧点を配賦する。
        added_load = (reverse[added] - directional0[1]).sum() / len(after)
        removed_load = -(baseline_reverse[removed] - directional0[1]).sum() / len(after)
        if not np.isclose(added_load + removed_load, reverse_d, atol=1e-10):
            raise ValueError("復号点→GTの増減寄与が閉じない")
        normal_add = (
            np.sum(
                (after[added] - self.xyz[ids[added]]) * self.normals[ids[added]], axis=1
            )
            ** 2
        )
        normal_rm = (
            np.sum(
                (before[removed] - self.xyz[ids0[removed]])
                * self.normals[ids0[removed]],
                axis=1,
            )
            ** 2
        )
        causal = {
            "forward_delta": float(forward_d),
            "reverse_delta": float(reverse_d),
            "symmetric_delta": max(directional) - max(directional0),
            "base_axis": "forward" if directional0[0] >= directional0[1] else "reverse",
            "new_axis": "forward" if directional[0] >= directional[1] else "reverse",
            "base_forward": directional0[0],
            "base_reverse": directional0[1],
            "forward": directional[0],
            "reverse": directional[1],
            "reverse_new_load": float(added_load),
            "reverse_removed_load": float(removed_load),
            "added_r2": mean(reverse[added]),
            "removed_r2": mean(baseline_reverse[removed]),
            "added_normal2": mean(normal_add),
            "removed_normal2": mean(normal_rm),
            "added_tangent2": mean(np.maximum(0.0, reverse[added] - normal_add)),
            "removed_tangent2": mean(
                np.maximum(0.0, baseline_reverse[removed] - normal_rm)
            ),
            "decoded_add": int(added.sum()),
            "decoded_remove": int(removed.sum()),
            "mpeg_directional_log_present": verified,
        }
        global_change = changes(forward0, forward, q * q)
        causal.update({f"forward_{k}": v for k, v in global_change.items()})
        for degrees, (rim, interior) in self.regions.items():
            for region, mask in (("rim", rim), ("interior", interior)):
                region_change = changes(forward0[mask], forward[mask], q * q)
                causal.update(
                    {f"{region}{degrees}_{k}": v for k, v in region_change.items()}
                )
        for radius in (0.75, 1.25):
            z = changes(forward0, forward, (q * radius) ** 2)
            causal.update({f"hole_{radius}_{k}": z[k] for k in ("opened", "closed")})
        patches, up, down = patch_damage(self.xyz, diff, q, origin)
        causal.update(patch_summary(up, down))
        # 最も大きな局所損失のみを保存し、広域散布と局所集中を対照できるようにする。
        hot = np.argsort(up - down)[-12:][::-1]
        hot = [i for i in hot if up[i] - down[i] > 1e-8]
        hotspots = [
            dict(x2=patches[i].tolist(), increase=up[i], decrease=down[i]) for i in hot
        ]
        return causal, hotspots


class Proxies:
    """推論側で利用可能な凍結X0とSR座標だけを入力にする。"""

    def __init__(self, baseline, before):
        self.q = baseline["width"]
        self.origin = baseline["signature"]["origin"]
        x0 = grid(baseline["row"]) * self.q
        self.plan = np.unique(x0, axis=0)
        self.sample = self.plan[
            np.linspace(
                0, len(self.plan) - 1, min(32768, len(self.plan)), dtype=np.int64
            )
        ]
        self.sample_surface = surface(self.plan, self.sample)
        self.plan_tree = cKDTree(self.plan)
        self.reverse_before, _ = sq_nearest(self.plan_tree, before)
        self.baseline = baseline

    def features(self, candidate, after, trees):
        b = self.baseline
        n0, n1 = b["signature"]["counts"]
        values = structural(
            b["row"]["actual"]["low"], n0, n1, candidate["target"], self.q
        )
        coverage = coverage_features(
            self.sample, self.sample_surface, *trees, self.q, self.origin
        )
        rev, _ = sq_nearest(self.plan_tree, after)
        norm = self.q ** 2
        reverse_delta = (mean(rev) - mean(self.reverse_before)) / norm
        a0, _ = sq_nearest(trees[0], self.sample)
        a1, _ = sq_nearest(trees[1], self.sample)
        proxy_forward0, proxy_reverse0 = (
            mean(a0) / norm,
            mean(self.reverse_before) / norm,
        )
        coverage["proxy_reverse"] = reverse_delta
        coverage["proxy_asymmetry"] = proxy_forward0 - proxy_reverse0
        coverage["proxy_symmetric"] = max(mean(a1) / norm, mean(rev) / norm) - max(
            proxy_forward0, proxy_reverse0
        )
        return dict(basic={k: float(v) for k, v in values.items()}, spatial=coverage)


def metadata(base, cohort, c):
    a, b = c["sign"]
    return dict(
        cohort=cohort,
        frame=base["frame"],
        series=base["series"],
        width=base["width"],
        a=a,
        b=b,
    )


def tables(run):
    p = run / "pairs"
    for path in sorted(p.glob("*.json")):
        yield read_json(path)


def save_tables(run):
    paired = list(tables(run))
    for name, content in (
        ("causes", [dict(r["key"], **r["causal"], **r["label"]) for r in paired]),
        (
            "proxy_features",
            [
                dict(r["key"], **r["features"]["basic"], **r["features"]["spatial"])
                for r in paired
            ],
        ),
        ("hotspots", [dict(r["key"], **h) for r in paired for h in r["hotspots"]]),
    ):
        with (run / f"{name}.csv").open("w") as out:
            writer = csv.DictWriter(out, fieldnames=list(content[0]))
            writer.writeheader()
            writer.writerows(content)


def run_analysis(run):
    pairs = run / "pairs"
    pairs.mkdir(parents=True, exist_ok=True)
    protocol = read_json(SOURCE / "study/protected/protocol.json")
    train = {r["entry"]["id"]: r["entry"] for r in protocol["train"]}
    items = sorted(
        [
            (b, c, cohort)
            for cohort in ("study", "half_width")
            for b, c in cases(SOURCE / cohort)
        ],
        key=lambda item: (item[0]["frame"], item[0]["width"], item[2]),
    )
    frame = None
    for base, variants, cohort in items:
        todo = [
            (
                c,
                pairs
                / f"{cohort}_{base['frame']}_{base['width']}_{c['sign'][0]}_{c['sign'][1]}.json",
            )
            for c in variants
            if c["valid"]
        ]
        todo = [(c, dst) for c, dst in todo if not dst.exists()]
        if not todo:
            continue
        if frame != base["frame"]:
            frame = base["frame"]
            gt = GroundTruth(train[frame]["source"], base["gt_sha256"])
            if len(gt.xyz) != train[frame]["points"]:
                raise ValueError("Original GTの重複除去がMPEGの点数と一致しない")
        before = decoded(base["row"])
        bt = cKDTree(before)
        old_forward, _ = sq_nearest(bt, gt.xyz)
        old_reverse = sq_nearest(gt.tree, before)
        check_mpeg(base["row"], [mean(old_forward), mean(old_reverse[0])])
        proxy = Proxies(base, before)
        for c, dst in todo:
            after = decoded(c["row"])
            trees = bt, cKDTree(after)
            g, hotspots = gt.evaluate(
                base, c, after, before, trees, old_forward, old_reverse
            )
            x = proxy.features(c, after, trees)
            label = dict(
                bits=c["row"]["bits"],
                base_bits=base["row"]["bits"],
                d1_psnr_delta=c["row"]["d1_psnr"] - base["row"]["d1_psnr"],
                d2_psnr_delta=c["row"]["d2_psnr"] - base["row"]["d2_psnr"],
                delta_d1=c["axes"][0],
                delta_d2=c["axes"][1],
            )
            atomic_json(
                dst,
                dict(
                    key=metadata(base, cohort, c),
                    label=label,
                    causal=g,
                    features=x,
                    hotspots=hotspots,
                ),
            )
        print(cohort, base["frame"], base["width"], "checked", len(todo), flush=True)
    if len(list(tables(run))) != 160:
        raise ValueError("160件の保存済み候補が揃わなかった")
    save_tables(run)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    args = p.parse_args()
    run_analysis(args.run)


if __name__ == "__main__":
    main()
