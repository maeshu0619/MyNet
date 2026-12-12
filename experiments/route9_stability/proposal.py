"""実行可能なspreadを先にマスクし、行動の構成要素を追跡する。"""

from functools import lru_cache
import numpy as np
import torch
from torch.distributions import Normal

from experiments.route9_online.proposal import (
    FAMILIES,
    Proposer as Online,
    View as OnlineView,
    categorical,
    cells_of,
    selected_key,
    tagged,
)


class View(OnlineView):
    def __init__(self, pool, anchor):
        super().__init__(pool, anchor)
        self.witnesses = set()
        for j in range(3):
            for index in (np.argmin(self.state.x[:, j]), np.argmax(self.state.x[:, j])):
                self.witnesses.add(tuple(self.state.x[index] // 4))

    @lru_cache(maxsize=48)
    def spread_groups(self, add, amount):
        hidden = {tuple(np.asarray(p) // 4) for p in add} | self.witnesses
        threshold = (self.state.budget - len(add)) // amount
        same = {}
        for c in self.prunable:
            if c not in hidden and self.state.cell_count[c] <= threshold:
                same.setdefault(tuple(v % 2 for v in c), []).append(c)
        return {
            parity: tuple(cells)
            for parity, cells in same.items()
            if len(cells) >= amount
        }

    def spread_mask(self, start, amounts):
        add = tuple(map(tuple, start.get("add", ())))
        return {
            n: self.spread_groups(add, n) for n in amounts if self.spread_groups(add, n)
        }

    def spread(self, start, size, center, weights, groups):
        parity = tuple(v % 2 for v in center)
        ranked = self.rank(groups[parity], cells_of(start), center, weights)
        chosen = [center] + [c for c in ranked if c != center][: size - 1]
        row = self.edits.make(chosen, "amount", start.get("add", ()))
        if row is None or len(cells_of(row)) != size:
            raise AssertionError("事前合法マスクと実際のX0合成が不一致")
        return tagged(row, "spread")

    def close(self):
        self.spread_groups.cache_clear()
        super().close()


class Proposer(Online):
    def propose(self, view, start, settings, greedy_rank=None):
        context = self.context(view.context(start))
        names = view.available(start)
        if settings.get("archive_local") and "spread" in names:
            # 成功Planの再探索には全置換を混ぜない。基準からの広域枠は通常通り残す。
            names.remove("spread")
        old = cells_of(start)
        masks = None
        if settings["packing"] == "legal" and "spread" in names:
            masks = view.spread_mask(
                start, view.amounts("spread", old, settings["phase"])
            )
            if not masks:
                names.remove("spread")
        ids = [FAMILIES.index(n) for n in names]
        d = categorical(
            self.families(context)[ids] / settings["temperature"], settings["epsilon"]
        )
        greedy = greedy_rank is not None
        if greedy and greedy_rank >= len(ids):
            return start, None, {"family": "stop", "no_candidate": True}
        j = d.probs.argsort(descending=True)[greedy_rank] if greedy else d.sample()
        family = names[int(j)]
        parts = {"family": d.log_prob(j)}
        audit = dict(
            family=family,
            probability={n: float(p) for n, p in zip(names, d.probs.detach())},
            p_family=float(d.probs[j].detach()),
            amount=0,
            spread_options=list(masks) if masks is not None else None,
        )
        if family == "stop":
            return (
                start,
                parts,
                dict(
                    audit,
                    realized=True,
                    parts={"family": float(parts["family"].detach())},
                ),
            )

        onehot = context.new_zeros(len(FAMILIES))
        onehot[FAMILIES.index(family)] = 1
        cond = torch.cat((context, onehot))
        amounts = (
            tuple(masks)
            if family == "spread" and masks is not None
            else view.amounts(family, old, settings["phase"])
        )
        mag = torch.tensor(amounts, dtype=torch.float32).log1p().unsqueeze(1) / 5
        d = categorical(
            self.amount(torch.cat((cond.expand(len(amounts), -1), mag), 1)).squeeze(1)
            / settings["temperature"],
            settings["epsilon"],
        )
        j = d.probs.argmax() if greedy else d.sample()
        parts["amount"] = d.log_prob(j)
        audit.update(amount=amounts[int(j)], p_amount=float(d.probs[j].detach()))
        size = audit["amount"]
        cond = torch.cat((cond, mag[j]))
        cells = (
            sorted(c for group in masks[size].values() for c in group)
            if family == "spread" and masks is not None
            else view.positions(family, old)
        )
        x = view.cell_tensor(cells, old)
        logits = self.where(torch.cat((x, cond.expand(len(cells), -1)), 1)).squeeze(1)
        d = categorical(logits / settings["temperature"], settings["epsilon"])
        k = d.probs.argmax() if greedy else d.sample()
        parts["where"] = d.log_prob(k)
        center = cells[int(k)]
        mu = self.layout(torch.cat((cond, x[k]))).tanh()
        normal = Normal(mu, settings["sigma"])
        layout = mu.detach() if greedy else normal.sample()
        if not greedy:
            parts["layout"] = normal.log_prob(layout).sum()
        weights = layout.detach().numpy()
        if family == "spread" and masks is not None:
            action = view.spread(start, size, center, weights, masks[size])
        else:
            action = view.materialize(start, family, size, center, weights)
        realized = action is not None
        reason = None
        if not realized:
            reason = "geometry_or_budget"
            if family == "spread" and masks is None:
                add = start.get("add", ())
                protected = {tuple(np.asarray(p) // 4) for p in add}
                ranked = view.rank(cells, old, center, weights)
                attempted = view.edits.extend(set(), size, ranked, protected)
                if attempted is None:
                    reason = "separation_capacity"
                elif (
                    sum(view.state.cell_count[c] for c in attempted) + len(add)
                    > view.state.budget
                ):
                    reason = "x0_budget"
                else:
                    reason = "boundary_or_empty"
        if realized:
            start_removed = cells_of(start)
            removed = cells_of(action)
            if family in ("repair", "add"):
                actual = len(action.get("add", ())) - len(start.get("add", ()))
            elif family == "trim":
                actual = len(start_removed - removed)
            elif family == "spread":
                actual = len(removed)
            else:
                actual = len(removed - start_removed)
            # 修正経路では要求Amountを変えた候補に元のAmountの確率を付けない。
            if settings["packing"] == "legal" and actual != size:
                realized = False
                reason = "amount_mismatch"
        audit.update(
            where=tuple(map(int, center)),
            p_where=float(d.probs[k].detach()),
            realized=realized,
            failure_reason=reason,
            actual_amount=actual if realized else 0,
            support=len(cells),
            layout_std=settings["sigma"],
            same_edit=selected_key(action) == selected_key(start) if realized else True,
            parts={name: float(v.detach()) for name, v in parts.items()},
        )
        return (action if realized else start), parts, audit
