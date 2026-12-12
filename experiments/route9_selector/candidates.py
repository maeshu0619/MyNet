"""測定・推論で共有する候補と、編集差分の局所特徴。"""
from itertools import product

import numpy as np
import torch

from experiments.route9_precision.edits import WIDTH
from experiments.route9_online.proposal import STRUCTURE
from experiments.route9_stability.proposal import View, cells_of, selected_key

WIDTH_BASE = WIDTH + STRUCTURE
WIDTH_LOCAL = 18
SUPPORTED = (1.25, 1.5, 1.75, 2.25, 2.5, 3.0)
PROTOCOL = "matched_2x2"
NEIGHBORS = tuple(o for o in product((-1, 0, 1), repeat=3) if any(o))


def activated(row):
    return set(map(tuple, row.get("activated", ())))


class ViewFeatures(View):
    def shortlist(self, actor):
        anchor = self.anchor
        old = cells_of(anchor)
        settings = dict(
            phase=3,
            epsilon=0.0,
            temperature=1.0,
            sigma=0.28,
            packing="legal",
            archive_local=True,
        )
        learned = [actor.propose(self, anchor, settings, i)[0] for i in range(5)]
        controls = self.fixed(anchor, 3)
        seen = {selected_key(anchor)}
        # 同じ優先順・同じ上限で、上位の既存近傍と生成近傍を測る。
        rows = []
        for family in (controls, learned):
            kept = 0
            for row in family:
                actual = cells_of(row)
                distance = len(actual ^ old) + len(activated(row) ^ activated(anchor))
                key = selected_key(row)
                if 0 < distance <= 8 and key not in seen:
                    seen.add(key)
                    rows.append(row)
                    kept += 1
                    if kept == 2:
                        break
        return rows

    def local(self, row):
        # 元のNative確率と整数占有から作る代理特徴。SOPAの再符号化は行わない。
        anchor = self.anchor
        x = self.state
        old, new = cells_of(anchor), cells_of(row)
        ao, an = activated(anchor), activated(row)
        lost = sorted((new - old) | (ao - an))
        recovered = sorted((old - new) | (an - ao))
        blocked = new

        def present(c, removed, added):
            return c in added or (c in x.occupied and c not in removed)

        def profile(cells, removed, added):
            out = np.zeros(5)
            for c in cells:
                mass = self.edits.coverage.cells.get(c, (0, None))[0]
                native = self.env.native.get(c)
                p = 0.5 if native is None else np.clip(native, 1e-5, 1 - 1e-5)
                support = sum(
                    present(tuple(a + b for a, b in zip(c, o)), removed, added)
                    for o in NEIGHBORS
                )
                parent = tuple(k // 2 * 2 for k in c)
                siblings = sum(
                    present(tuple(a + b for a, b in zip(parent, o)), removed, added)
                    for o in product((0, 1), repeat=3)
                )
                out += [
                    np.log1p(mass) / 8,
                    (-np.log2(p)) / 8,
                    support / 26,
                    siblings / 8,
                    native is not None,
                ]
            return out

        # 回復は反実仮想として、候補側ではなく元Plan側の周囲を読む。
        left, right = profile(lost, blocked, an), profile(recovered, old, ao)
        mass = lambda cells: sum(x.cell_count.get(c, 0) for c in cells)
        return [
            *left / 4,
            *right / 4,
            len(lost) / 4,
            len(recovered) / 4,
            mass(lost) / 24,
            mass(recovered) / 24,
            np.log2(self.env.v / 2.0),
            np.log1p(x.n2) / 13,
            np.log1p(x.n0 / max(x.n2, 1)) / 4,
            np.log1p(anchor.get("cost", 0)) / 8,
        ]

    def vectors(self, rows):
        return torch.cat(
            (
                self.candidates_x(rows, True),
                torch.tensor(
                    [self.local(r) for r in rows], dtype=torch.float32
                ).reshape(len(rows), WIDTH_LOCAL),
            ),
            1,
        )
