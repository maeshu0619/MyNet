"""同じ移送元を使う配置対照と、合法な占有の連鎖削減。"""
from collections import defaultdict
from dataclasses import replace
from itertools import permutations, product

import numpy as np
from scipy.spatial import cKDTree

from experiments.route9.array_ops import unique_rows
from experiments.route9_patch_rd.patch import Move, apply, bundle
from models.utils.pointcloud.autonomous_context_arrays import RowIndex

PLACEMENTS = tuple(
    (perm, flip)
    for perm in permutations(range(3))
    for flip in product((False, True), repeat=3)
)


def transformed(points, placement):
    perm, flip = placement
    a = points[:, perm]
    return np.where(flip, 3 - a, a)


def sources(patches, unit, level, seed):
    cells = patches.cells
    scale = 2 ** (level - 2)
    parent, inverse, count = unique_rows(
        cells.keys // scale, return_inverse=True, return_counts=True
    )
    ids = np.flatnonzero((cells.counts == unit) & (count[inverse] == 1))
    rng = np.random.default_rng(seed)
    ids = rng.permutation(ids)[:144]
    return ids


def alternatives(patches, unit, level, seed, limit=8):
    cells = patches.cells
    index = cKDTree(cells.keys)
    low, high = patches.box
    scale = 2 ** (level - 2)
    choices = {}
    for i in sources(patches, unit, level, seed):
        src = cells.keys[i]
        rem = cells[i]
        if np.any((rem == low) | (rem == high)):
            continue
        _, ids = index.query(src, k=min(40, len(cells.keys)))
        found = []
        for j in np.atleast_1d(ids):
            dst = cells.keys[j]
            if (
                np.array_equal(src // scale, dst // scale)
                or np.max(np.abs(dst - src)) > 2 * scale
            ):
                continue
            have = RowIndex(unique_rows(cells[j] // 2))
            add = rem + 4 * (dst - src)
            if np.any((add < low) | (add > high)) or np.any(have.find(add // 2) >= 0):
                continue
            move = Move(src, dst, rem, add, 0.0, "cascade")
            found.append(replace(move, coverage=patches.geometry(move)))
            if len(found) >= limit:
                break
        if len(found) >= 2:
            choices[tuple(src)] = found
    return choices


def alternate_placement(patches, move):
    # X1内の相対形状を保つ剛体的な置換。最小局所誤差の別配置を一つ使用。
    cells = patches.cells
    original = unique_rows(move.add)
    idx = cells.index.find(move.target[None])[0]
    have = RowIndex(unique_rows(cells[idx] // 2))
    low, high = patches.box
    best = None
    for p in PLACEMENTS[1:]:
        point = unique_rows(transformed(move.remove % 4, p) + 4 * move.target)
        if (
            np.array_equal(point, original)
            or np.any((point < low) | (point > high))
            or np.any(have.find(point // 2) >= 0)
        ):
            continue
        proposal = replace(move, add=point)
        error = patches.geometry(proposal)
        if best is None or error < best.coverage:
            best = replace(proposal, coverage=error)
    return best


def paired(patches, depth, unit, amount, seed, with_placement=True):
    options = alternatives(patches, unit, depth, seed)
    # 両方を成立させる共通移送元だけを選び、移送元や費用の差を排除。
    order = sorted(options.values(), key=lambda v: min(m.coverage for m in v))
    groups = defaultdict(list)
    used = set()
    scale = 2 ** (depth - 2)
    for v in order:
        eligible = [
            m
            for m in v
            if not used & m.parents
            and (
                not groups["near"]
                or all(
                    tuple(m.target // scale) != tuple(s.source // scale)
                    and tuple(m.source // scale) != tuple(s.target // scale)
                    for arm in groups.values()
                    for s in arm
                )
            )
        ]
        if len(eligible) < 2:
            continue
        nearest = eligible[0]
        support = min(eligible[1:], key=lambda m: m.coverage)
        placed = alternate_placement(patches, support) if with_placement else None
        if with_placement and placed is None:
            continue
        groups["near"].append(nearest)
        groups["cover"].append(support)
        if placed is not None:
            groups["place"].append(placed)
        used.update(nearest.parents | support.parents)
        if len(groups["cover"]) == amount:
            return dict(groups)
    return {}


def depth_counts(before, after):
    return {
        f"x{level}": [len(unique_rows(x // (2 ** level))) for x in (before, after)]
        for level in range(2, 8)
    }


def sequential(patches, unit, reseed, build):
    # 第一段の位置を確定してから残りを選ぶ。Actualで後続を選び直さない。
    first = paired(patches, 4, unit, 2, reseed, False)
    if not first:
        return {}
    prefix = first["cover"][:1]
    before = patches.x0
    state = apply(before, prefix)
    fresh = build(state)
    options = alternatives(fresh, unit, 4, reseed + 1)
    moves = sorted((m for v in options.values() for m in v), key=lambda m: m.coverage)
    exclude = set(prefix[0].parents)
    # 同額比較で累積X0費用と最終集合差が一致するよう、移送を同じ親へ戻さない。
    new = next((m for m in moves if not exclude & m.parents), None)
    out = {"prefix": state, "single_batch": apply(before, first["cover"])}
    if new is not None:
        out["sequential"] = apply(state, [new])
    # 被覆修復は先に空いたX2の隣の子へ局所置換する。
    if new is not None:
        pref = prefix[0].source
        candidates = []
        cells = fresh.cells
        low, high = fresh.box
        shifts = np.array(list(product(range(-2, 3), repeat=3)))
        destinations = pref + shifts
        valid = fresh.parents.index.find(destinations // 2) >= 0
        valid &= fresh.root.index.find(destinations) >= 0
        valid &= cells.index.find(destinations) < 0
        for dst in destinations[valid]:
            nearby = dst + shifts
            for src, idx in zip(nearby, cells.index.find(nearby)):
                if idx < 0 or cells.counts[idx] != unit:
                    continue
                rev = cells[idx]
                add = rev + 4 * (dst - src)
                if np.any((rev == low) | (rev == high)) or np.any(
                    (add < low) | (add > high)
                ):
                    continue
                candidates.append(Move(src, dst, rev, add, 0.0, "repair"))
        choices = [
            m
            for m in candidates
            if np.max(np.abs(m.target - pref)) <= 2
            and len(m.remove) == unit
            and not exclude & m.parents
        ]
        if choices:
            restore = min(choices, key=lambda m: fresh.geometry(m))
            out["repair"] = apply(state, [restore])
    return out


def parent_block(patches, level, x0_budget, seed):
    """子を複数持つ上位親を、空X1に分けて移送する。"""
    from experiments.route9_rd_explore.swaps import Groups

    size = 2 ** level
    groups = Groups(patches.x0, size)
    x2 = patches.cells.keys
    index = cKDTree(x2 * 4 + 1.5)
    root = cKDTree(patches.root.xyz)
    x1 = RowIndex(unique_rows(patches.x0 // 2))
    low, high = patches.box
    ids = np.flatnonzero(groups.counts == x0_budget)
    ids = np.random.default_rng(seed).permutation(ids)[:72]
    results = []
    for i in ids:
        source = groups[i]
        if np.any((source == low) | (source == high)):
            continue
        _, near = index.query(source.mean(axis=0), k=min(64, len(x2)))
        cells = x2[np.atleast_1d(near)]
        keep = np.any((cells * 4) // size != groups.keys[i], axis=1)
        cells = cells[keep]
        if not len(cells):
            continue
        children = np.array(list(product(range(2), repeat=3)))
        vacant = (cells[:, None, :] * 2 + children).reshape(-1, 3)
        vacant = vacant[x1.find(vacant) < 0]
        parts = Groups(source, 2)
        if len(vacant) < len(parts.keys):
            continue
        choices = []
        for surface_weight in (0.0, 4.0):
            add = []
            available = np.ones(len(vacant), dtype=bool)
            for k, src in enumerate(parts.keys):
                block = parts[k]
                dst = 2 * vacant[:, None, :] + block[None, :, :] % 2
                allowed = available & np.all((dst >= low) & (dst <= high), axis=(1, 2))
                ids_ = np.flatnonzero(allowed)
                if not len(ids_):
                    break
                candidates = dst[ids_]
                distances = np.square(candidates - block[None, :, :]).mean(axis=(1, 2))
                if surface_weight:
                    g = root.query(candidates.reshape(-1, 3))[0].reshape(
                        len(candidates), len(block)
                    )
                    distances = distances + surface_weight * np.square(g).mean(axis=1)
                pick = int(ids_[int(distances.argmin())])
                available[pick] = False
                add.append(dst[pick])
            if len(add) != len(parts.keys):
                break
            target = np.concatenate(add)
            choices.append(
                Move(source[0] // 4, target[0] // 4, source, target, 0.0, "block")
            )
        if len(choices) != 2:
            continue
        if np.array_equal(unique_rows(choices[0].add), unique_rows(choices[1].add)):
            continue
        risk = np.square(root.query(choices[1].add)[0]).mean()
        results.append((float(risk), choices))
    if not results:
        return {}
    a, b = min(results, key=lambda item: item[0])[1]
    return {"near": a, "surface": b}


def activate(patches, removed, depth):
    """同じ移送元で、既存の別X3に属する空きX2を復活させる。"""
    cells = patches.cells
    root = patches.root
    scale = 2 ** (depth - 2)
    lo, hi = patches.box
    absent = root.keys[cells.index.find(root.keys) < 0]
    ok = patches.parents.index.find(absent // 2) >= 0
    absent = absent[ok]
    if not len(absent):
        return None
    tree = cKDTree(absent)
    source_parents = {tuple(m.source // 2) for m in removed}
    src_super = {tuple(m.source // scale) for m in removed}
    out = []
    used = set()
    for move in removed:
        _, ids = tree.query(move.source, k=min(40, len(absent)))
        choices = []
        for dst in absent[np.atleast_1d(ids)]:
            if (
                tuple(dst // 2) in source_parents | used
                or tuple(dst // scale) in src_super
                or np.max(np.abs(dst - move.source)) > 2 * scale
            ):
                continue
            a = move.remove + 4 * (dst - move.source)
            if np.any((a < lo) | (a > hi)):
                continue
            item = replace(move, target=dst, add=a, kind="activate")
            choices.append(replace(item, coverage=patches.geometry(item)))
        if not choices:
            return None
        pick = min(choices, key=lambda m: m.coverage)
        used.add(tuple(pick.target // 2))
        out.append(pick)
    return out
