"""復号形状だけから局所被覆・密度・法線方向の特徴を抽出する。"""

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from models.utils.pointcloud.autonomous_context_arrays import RowIndex
from utils.compress.ply_io import read_ply_xyz


def decoded(path, origin, width):
    grid = read_ply_xyz(path) / width - np.asarray(origin)
    # 保存PLYの物理座標を元の整数格子に戻す。
    integer = np.rint(grid)
    if not np.allclose(grid, integer, atol=1e-8, rtol=0):
        raise ValueError("復号PLYを整数格子へ逆変換できない")
    return unique_rows(integer.astype(np.int64))


def structural(low, n0, n1, target, width):
    x2 = np.load(low)[:, 1:]
    _, counts = unique_rows(x2 // 2, return_counts=True)
    histogram = np.bincount(counts, minlength=9)[1:] / len(counts)
    return {
        "log_q": np.log(width),
        "n0_n1": n0 / n1,
        "n1_n2": n1 / len(x2),
        "n0_delta": (target[0] - n0) / n0,
        "n1_delta": (target[1] - n1) / n1,
        **{f"x3_children_{i + 1}": x for i, x in enumerate(histogram)},
    }


def local_differences(changed, background, tree):
    if not len(changed):
        return dict(distance=0.0, neighbors=0.0, normal=0.0, tangent=0.0, thickness=0.0)
    # 計測する局所点数を固定し、大幅な入れ替わりでの計算量を抑える。
    sample = changed[
        np.linspace(0, len(changed) - 1, min(len(changed), 2048), dtype=np.int64)
    ]
    distance, index = tree.query(sample, k=min(12, len(background)))
    if distance.ndim == 1:
        distance, index = distance[:, None], index[:, None]
    near = background[index]
    mean = near.mean(axis=1)
    centered = near - mean[:, None, :]
    values, vectors = np.linalg.eigh(
        centered.transpose(0, 2, 1) @ centered / near.shape[1]
    )
    delta = sample - mean
    perpendicular = np.abs(np.sum(delta * vectors[:, :, 0], axis=1))
    parallel = np.sqrt(np.maximum(0.0, np.sum(delta ** 2, axis=1) - perpendicular ** 2))
    return dict(
        distance=float(np.mean(distance[:, 0])),
        neighbors=float(np.mean(np.sum(distance <= 1.75, axis=1))),
        normal=float(np.mean(perpendicular)),
        tangent=float(np.mean(parallel)),
        thickness=float(np.mean(values[:, 0] / np.maximum(1e-12, values.sum(axis=1)))),
    )


class Geometry:
    def __init__(self, before):
        self.before = before
        self.tree = cKDTree(before)
        self.index = RowIndex(before)
        self.x2, self.occ = unique_rows(before // 4, return_counts=True)

    def compare(self, after):
        added = after[self.index.find(after) < 0]
        removed = self.before[RowIndex(after).find(self.before) < 0]
        voxels = len(self.before)
        touched = len(unique_rows(np.concatenate((added, removed)) // 4))
        rows = dict(
            sr_add_frac=len(added) / voxels,
            sr_remove_frac=len(removed) / voxels,
            sr_touched_x2=touched / len(self.x2),
        )
        for label, points, background, tree in (
            ("add", added, self.before, self.tree),
            ("remove", removed, after, cKDTree(after)),
        ):
            cells, counts = unique_rows(points // 4, return_counts=True)
            local = local_differences(points, background, tree)
            rows.update({f"sr_{label}_{k}": v for k, v in local.items()})
            rows[f"sr_{label}_concentration"] = float(
                counts.max(initial=0) / max(1, len(points))
            )
            index = RowIndex(self.x2).find(cells)
            rows[f"sr_{label}_cell_occupancy"] = float(
                np.dot(counts[index >= 0], self.occ[index[index >= 0]])
                / max(1, len(points))
            )
        return rows


class PlanCoverage:
    """Actor64の編集済みX0を固定参照にして復号点の被覆差を測る。"""

    def __init__(self, planned_x0, baseline):
        self.sample = planned_x0[
            np.linspace(
                0, len(planned_x0) - 1, min(32768, len(planned_x0)), dtype=np.int64
            )
        ]
        self.plan_tree = cKDTree(planned_x0)
        _, idx = self.plan_tree.query(self.sample, k=min(12, len(planned_x0)))
        local = planned_x0[idx]
        centered = local - local.mean(axis=1, keepdims=True)
        self.axes = np.linalg.eigh(centered.transpose(0, 2, 1) @ centered)[1][:, :, 0]
        old_r, old_i = cKDTree(baseline).query(self.sample)
        self.base_distance = old_r ** 2
        self.base_plane = (
            np.sum((baseline[old_i] - self.sample) * self.axes, axis=1) ** 2
        )
        self.base_sum = np.square(self.plan_tree.query(baseline)[0]).sum()
        self.base_reverse = self.base_sum / len(baseline)
        self.baseline = baseline
        self.baseline_index = RowIndex(baseline)

    def compare(self, after):
        distance, idx = cKDTree(after).query(self.sample)
        squared = distance ** 2
        difference = squared - self.base_distance
        plane = np.sum((after[idx] - self.sample) * self.axes, axis=1) ** 2
        added = after[self.baseline_index.find(after) < 0]
        removed = self.baseline[RowIndex(after).find(self.baseline) < 0]
        added_cost = np.square(self.plan_tree.query(added)[0]).sum()
        removed_cost = np.square(self.plan_tree.query(removed)[0]).sum()
        return dict(
            plan_forward=float(difference.mean()),
            plan_reverse=float(
                (self.base_sum + added_cost - removed_cost) / len(after)
                - self.base_reverse
            ),
            plan_gap_gain=float(-np.minimum(difference, 0.0).mean()),
            plan_gap_loss=float(np.maximum(difference, 0.0).mean()),
            plan_plane=float((plane - self.base_plane).mean()),
        )
