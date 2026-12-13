"""サンプルされたWhereが実編集に届くかを、最小限のマスクで比較する。"""

from experiments.route9_precision.edits import OFFSETS
from experiments.route9_selector.candidates import ViewFeatures, cells_of


class AnchoredView(ViewFeatures):
    """比較専用。優先位置はActor自身の抽選またはgreedyで決まる。"""

    def available(self, start):
        old = cells_of(start)
        result = super().available(start)
        return [
            fam
            for fam in result
            if fam not in ("grow", "repair") or self.positions(fam, old)
        ]

    def positions(self, family, old):
        candidates = super().positions(family, old)
        if family == "grow":
            blocked = set()
            for c in old:
                self.edits.block(blocked, c)
            return tuple(c for c in candidates if c not in blocked)
        if family == "repair":
            return tuple(
                c
                for c in candidates
                if any(
                    tuple(a + b for a, b in zip(c, offset)) in old for offset in OFFSETS
                )
            )
        return candidates

    def rank(self, positions, old, center, weights):
        ranked = super().rank(positions, old, center, weights)
        # 既存の合法性・費用チェックを適用する前の順番だけを変更する。
        return (
            [center] + [p for p in ranked if p != center]
            if center in positions
            else ranked
        )
