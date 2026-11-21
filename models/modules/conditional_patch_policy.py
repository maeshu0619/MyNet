"""Learned local final occupancy; no codec search, expert plan or gain sorting."""
import hashlib
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical


def packed(rows):
    from models.utils.loss.exact_geometry_reference import integer_keys

    value = integer_keys(np.asarray(rows, dtype=np.int64).reshape(-1, 3))
    if value is None:
        raise ValueError("Patch coordinates outside exact packing range")
    return value


def membership(sorted_keys, queries):
    keys = packed(queries)
    pos = np.searchsorted(sorted_keys, keys)
    return (pos < len(sorted_keys)) & (sorted_keys[pos.clip(0, len(sorted_keys) - 1)] == keys)


class ConditionalPatchPolicy(nn.Module):
    """Region encoder, Where, Amount and 16-cell occupancy-change decoder."""

    def __init__(self, hidden=32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(46, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU()
        )
        self.where = nn.Linear(hidden, 1)
        self.amount = nn.Linear(hidden, 5)
        self.occupancy = nn.Linear(hidden, 16)
        self.region_amount = nn.Linear(hidden, 6)
        self._native = None

    def local_native(self, args, sites):
        from pathlib import Path

        p = Path(args._autonomous_native_context_path)
        shared = getattr(self, "_native_shared_ref", lambda: None)()
        if shared is not None:
            keys, probabilities, _ = shared.native(p)
            probs = probabilities.astype(np.float32, copy=False)
            query = packed(sites // 2 ** (args.sparsepcgc_scale_ae + args.sparsepcgc_scale_sr))
            pos = np.searchsorted(keys, query)
            safe = pos.clip(0, len(keys) - 1)
            probability = np.where((pos < len(keys)) & (keys[safe] == query), probs[safe], 0.5)
            return (
                np.log(probability.clip(1e-6, 1 - 1e-6) / (1 - probability.clip(1e-6, 1 - 1e-6)))
                / 16.0
            )
        st = p.stat()
        key = (str(p), st.st_mtime_ns, st.st_size)
        if self._native is None or self._native[0] != key:
            with np.load(p, allow_pickle=False) as z:
                keys = packed(z["coords"])
                order = np.argsort(keys)
                probabilities = z["probability"].astype(np.float32)[order]
                self._native = (key, keys[order], probabilities)
        _, keys, probs = self._native
        query = packed(sites // 2 ** (args.sparsepcgc_scale_ae + args.sparsepcgc_scale_sr))
        pos = np.searchsorted(keys, query)
        safe = pos.clip(0, len(keys) - 1)
        p = np.where((pos < len(keys)) & (keys[safe] == query), probs[safe], 0.5)
        return np.log(p.clip(1e-6, 1 - 1e-6) / (1 - p.clip(1e-6, 1 - 1e-6))) / 16.0

    def propose(self, coordinates, counts, args, original_count=None, protected=()):
        if self.training:
            devices = [coordinates.device.index or 0] if coordinates.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                torch.manual_seed(
                    (
                        int(getattr(args, "seed", 0))
                        + int(getattr(args, "_global_train_step", 0)) * 65537
                        + 29
                    )
                    & 0x7FFFFFFF
                )
                return self._propose(coordinates, counts, args, original_count, protected)
        return self._propose(coordinates, counts, args, original_count, protected)

    def _propose(self, coordinates, counts, args, original_count, protected):
        from models.utils.training.joint_voxel_policy import where_prefix_log_prob
        from models.utils.pointcloud.conditional_patch_geometry import compile_patch, apply_compiled
        from models.utils.training.conditional_progress import progress
        from .conditional_plan_value import condition_index

        rows = coordinates[0].detach().cpu().numpy().T.astype(np.int64)
        n = len(rows)
        keys = packed(rows)
        order = np.argsort(keys)
        sorted_keys = keys[order]
        # Uniform coordinate-order coverage, identical in training/evaluation.
        ids = np.linspace(0, n - 1, min(n, 1024), dtype=int)
        origins = np.unique(rows[ids] // 2 * 2, axis=0)
        cells = np.asarray(list(np.ndindex(4, 2, 2)), dtype=np.int64)
        sites = origins[:, None, :] + cells[None, :, :]
        widths = np.where(np.arange(len(origins)) % 2, 4, 2)
        legal = (cells[None, :, 0] < widths[:, None]) & (
            (sites > rows.min(0)) & (sites < rows.max(0))
        ).all(2)
        if protected:
            legal &= ~np.isin(packed(sites.reshape(-1, 3)), packed(list(protected))).reshape(-1, 16)
        before = membership(sorted_keys, sites.reshape(-1, 3)).reshape(-1, 16)
        native = self.local_native(args, sites.reshape(-1, 3)).reshape(-1, 16)
        span = np.maximum(rows.max(0) - rows.min(0), 1)
        centers = (origins - rows.min(0)) / span
        condition = np.tile(
            [
                np.log2(args.sparsepcgc_voxel_size),
                args.sparsepcgc_scale_ae,
                args.sparsepcgc_scale_sr,
            ],
            (len(origins), 1),
        )
        neighbor_sites = (
            origins[:, None, :]
            + np.asarray([[-1, 0, 0], [4, 0, 0], [0, -1, 0], [0, 2, 0], [0, 0, -1], [0, 0, 2]])[
                None, :, :
            ]
        )
        neighbors = membership(sorted_keys, neighbor_sites.reshape(-1, 3)).reshape(-1, 6)
        inputs = np.concatenate(
            [
                before,
                native,
                centers,
                condition,
                widths[:, None] / 4.0,
                neighbors,
                before.mean(1, keepdims=True),
            ],
            1,
        ).astype(np.float32)
        features = self.encoder(coordinates.new_tensor(inputs, dtype=torch.float32))
        where_logits = self.where(features).flatten()
        count_logits = self.region_amount(features.mean(0))
        stage = progress(args).stage(condition_index(args), args, self.training)
        temperature = 1.0 - 0.8 * stage["strength"] if self.training else 1.0
        count_distribution = Categorical(logits=count_logits / temperature)
        count_index = count_distribution.sample() if self.training else count_logits.argmax()
        count_choices = (0, 4, 8, 16, 32, 64)
        k = min(
            count_choices[int(count_index)],
            len(origins),
            int(getattr(args, "conditional_patch_max_regions", 64)),
        )
        if self.training:
            noise = -torch.log(-torch.log(torch.rand_like(where_logits).clamp(1e-7, 1 - 1e-7)))
            chosen = torch.argsort(where_logits + temperature * noise, descending=True)
            lp = count_distribution.log_prob(count_index) + where_prefix_log_prob(
                where_logits, chosen, k, 1.0, True, temperature
            )
        else:
            chosen = torch.argsort(where_logits, descending=True)
            lp = where_logits.sum() * 0.0
        chosen = chosen[:k]
        if not k:
            return (
                coordinates,
                dict(counts),
                lp,
                count_distribution.entropy(),
                dict(
                    regions=0,
                    accepted=0,
                    conflicts=0,
                    operations=[],
                    conditional_temperature=temperature,
                    network_only=True,
                ),
            )
        local = features[chosen]
        amount_logits = self.amount(local)
        cell_logits = self.occupancy(local)
        mask = torch.as_tensor(legal, device=features.device)[chosen]
        cell_logits = cell_logits.masked_fill(~mask, -1e9)
        # Region legality is independent of the sampled action.
        valid_region = mask.any(1)
        cell_logits = torch.where(valid_region[:, None], cell_logits, torch.zeros_like(cell_logits))
        distribution = Categorical(logits=amount_logits / temperature)
        amounts = distribution.sample() if self.training else amount_logits.argmax(1)
        if self.training:
            lp = lp + distribution.log_prob(amounts).sum()
        perturb = (
            -torch.log(-torch.log(torch.rand_like(cell_logits).clamp(1e-7, 1 - 1e-7)))
            if self.training
            else 0.0
        )
        permutations = torch.argsort(cell_logits + temperature * perturb, dim=1, descending=True)
        chosen_cpu = chosen.detach().cpu().tolist()
        amts = amounts.detach().cpu().tolist()
        perm_cpu = permutations.detach().cpu().tolist()
        valid_cpu = mask.sum(1).cpu().tolist()
        if self.training:
            ordered = torch.gather(cell_logits / temperature, 1, permutations)
            denominator = torch.logcumsumexp(ordered.flip(1), 1).flip(1)
            prefix = (
                torch.arange(16, device=features.device)[None, :]
                < torch.minimum(amounts, mask.sum(1))[:, None]
            )
            lp = lp + torch.where(prefix, ordered - denominator, torch.zeros_like(ordered)).sum()
        denominator = int(original_count if original_count is not None else n)
        used = dict(counts)
        limits = {
            op: int(denominator * float(args.test_route_max_operation_ratio)) for op in counts
        }
        all_remove = set()
        all_add = set()
        touched = set()
        operations = []
        conflicts = 0
        accepted = 0
        for i, region in enumerate(chosen_cpu):
            domain = set(map(tuple, sites[region][legal[region]]))
            if domain & touched:
                conflicts += 1
                continue
            old = set(map(tuple, sites[region][before[region]]))
            new = set(old)
            for index in perm_cpu[i][: min(amts[i], valid_cpu[i])]:
                p = tuple(sites[region, index])
                new.symmetric_difference_update([p])
            plan = compile_patch(old, new)
            local_occupied = set(old)
            if not apply_compiled(local_occupied, plan, limits, used):
                continue
            rem = set(plan["Prune"]) | {a for a, b in plan["Adjust"]}
            add = set(plan["Add"]) | {b for a, b in plan["Adjust"]}
            if not rem and not add:
                continue
            touched.update(domain)
            all_remove.update(rem)
            all_add.update(add)
            accepted += 1
            for op in ("Add", "Prune", "Adjust"):
                for item in plan[op]:
                    remove = (
                        [list(map(int, item[0]))]
                        if op == "Adjust"
                        else ([list(map(int, item))] if op == "Prune" else [])
                    )
                    addcoords = (
                        [list(map(int, item[1]))]
                        if op == "Adjust"
                        else ([list(map(int, item))] if op == "Add" else [])
                    )
                    operations.append(
                        dict(
                            candidate_id="patch:"
                            + hashlib.sha256(repr((op, item)).encode()).hexdigest(),
                            operation=op,
                            remove_coords=remove,
                            add_coords=addcoords,
                        )
                    )
        if all_remove:
            rk = np.sort(packed(list(all_remove)))
            pos = np.searchsorted(rk, keys)
            safe = pos.clip(0, len(rk) - 1)
            rows = rows[~((pos < len(rk)) & (rk[safe] == keys))]
        if all_add:
            rows = np.concatenate((rows, np.asarray(sorted(all_add))), 0)
        # Canonical, collision-free final output, same execution representation.
        rows = rows[np.argsort(packed(rows))]
        final = torch.as_tensor(
            rows.T.copy(), device=coordinates.device, dtype=coordinates.dtype
        ).unsqueeze(0)
        entropy = count_distribution.entropy() + (distribution.entropy().mean() if k else lp * 0.0)
        return (
            final,
            used,
            lp,
            entropy,
            dict(
                regions=k,
                accepted=accepted,
                conflicts=conflicts,
                operations=operations,
                conditional_temperature=temperature,
                network_only=True,
            ),
        )


class OperationConditionedPatchHeads(nn.Module):
    """Learn Add/Prune/Adjust residuals on the shared patch representation.

    Zero initialization preserves every original logit. No stream costs,
    hand-picked directions or desired edit ratios initialize these heads.
    """
    def __init__(self):
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            self.region=nn.Linear(48,3)
            self.site=nn.Linear(5,3)
            self.direction=nn.Linear(48,18)
            for p in self.parameters():nn.init.zeros_(p)


def conditioned_region_logits(actor,encoded,dynamic,operation):
    value=actor.region_where(encoded).flatten()+actor.region_state(dynamic).flatten()
    context=getattr(actor,'operation_context',None)
    return value if context is None else value+context.region(encoded)[:,operation]


def conditioned_site_logits(actor,inputs,operation):
    value=actor.site_where(inputs).flatten()
    context=getattr(actor,'operation_context',None)
    return value if context is None else value+context.site(inputs)[:,operation]


def conditioned_direction_logits(actor,encoded,operation):
    value=actor.direction(encoded)[1:7]
    context=getattr(actor,'operation_context',None)
    return value if context is None else value+context.direction(encoded).reshape(3,6)[operation]
