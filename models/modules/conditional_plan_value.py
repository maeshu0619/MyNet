"""One paired-state predictor shared by conditional plan value and Surrogate.

Targets are measured COMPLETE plans. No individual edit receives the plan's
label. Parts use the SAME original total-bit denominator; quality is measured
against raw GT after real decoding. Replay contains only detached CPU features.
"""
from collections import OrderedDict, deque
import hashlib
import json
import math
from pathlib import Path
import struct

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CONDITIONS = ((1, 0), (0, 1), (1, 1), (0, 2), (1, 2), (0, 3))
FEATURE_DIM = 152
OUTPUTS = ("sopa_pp", "slne_pp", "wrapper_pp", "geometry_times_150", "decoded_d1_delta_pp")


def condition_index(args):
    return CONDITIONS.index((int(args.sparsepcgc_scale_ae), int(args.sparsepcgc_scale_sr)))


class ConditionalPlanValue(nn.Module):
    """152 -> 128 -> 128 -> 5; total rate is an exact sum of part heads."""

    def __init__(self, hidden=128, include_d2=False, fixed_wrapper=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(FEATURE_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Linear(hidden, 5),
        )
        self.baseline = nn.Sequential(nn.Linear(63, 64), nn.SiLU(), nn.Linear(64, 3))
        nn.init.zeros_(self.baseline[-1].weight)
        nn.init.zeros_(self.baseline[-1].bias)
        self.include_d2=bool(include_d2)
        self.fixed_wrapper=bool(fixed_wrapper)
        if self.include_d2:
            self.d2_head=nn.Sequential(nn.Linear(FEATURE_DIM,64),nn.SiLU(),nn.Linear(64,1))
            self.rd_baseline=nn.Sequential(nn.Linear(63,64),nn.SiLU(),nn.Linear(64,1))
            nn.init.zeros_(self.rd_baseline[-1].weight);nn.init.zeros_(self.rd_baseline[-1].bias)
        self.register_buffer("regression_updates", torch.zeros((), dtype=torch.long))
        self.requires_grad_(False)

    def components(self, x, rate_fit=False):
        hidden=self.net[:-1](x)
        raw = self.net[-1](hidden)
        if self.include_d2:raw=torch.cat((raw,self.d2_head(x)),dim=-1)
        # AE=0 has no SLNE stream. This is a physical codec identity.
        mask = torch.ones_like(raw)
        mask[..., 1] = x[..., -2]
        if self.fixed_wrapper:mask[...,2]=0.
        prediction=raw*mask
        if rate_fit:
            # An extra rate teacher updates only the physical stream head;
            # geometry and quality keep their original shared representation.
            rate=self.net[-1](hidden.detach())
            return prediction,rate*mask[...,:5]
        return prediction

    def forward_raw(self, x):
        return self.components(x)[..., :3].sum(-1, keepdim=True)

    def forward(self, x):
        return self.forward_raw(x)

    def state_value(self, x):
        # GT16 + immutable Native40 + baseline/condition7. No action inputs.
        return self.baseline(torch.cat((x[..., :16], x[..., 48:88], x[..., -7:]), -1))

    def rd_state_value(self,x):
        return self.rd_baseline(torch.cat((x[...,:16],x[...,48:88],x[...,-7:]),-1))


class PairedStateFeatures:
    def __init__(self):
        self.native = OrderedDict()
        self.parents = OrderedDict()
        self.source_summaries = OrderedDict()
        from models.utils.pointcloud.conditional_plan_context import EditedCoarseContext

        self.local_context = EditedCoarseContext()

    def observation(self, args):
        path = Path(args._autonomous_native_context_path)
        s = path.stat()
        key = (str(path), s.st_size, s.st_mtime_ns, s.st_ctime_ns)
        if key not in self.native:
            with np.load(path, allow_pickle=False) as z:
                main = float(z["sopa_main_bits"])
                side = float(z["slne_actual_bits"])
                n = max(float(z["context_input_points"]), 1.0)
                stages = json.loads(str(z["sopa_stages"]))
                latent = (
                    np.tanh(z["slne_summary"].astype(np.float32) / 10.0)
                    if "slne_summary" in z
                    else np.zeros(32, np.float32)
                )
                symbols = max(sum(t["symbols"] for t in stages), 1)
                nll = sum(t["integer_cdf_nll_bits"] for t in stages)
                slne_nll = float(z["slne_nll_bits"]) if "slne_nll_bits" in z else 0.0
                obs = np.r_[
                    main / n,
                    side / n,
                    slne_nll / n,
                    nll / symbols,
                    latent,
                    len(stages) / 10.0,
                    symbols / n,
                    sum(t["occupied"] for t in stages) / symbols,
                    math.log1p(n),
                ]
            self.native[key] = (obs.astype(np.float32), main, side, n)
            while len(self.native) > 4:
                self.native.popitem(last=False)
        self.native.move_to_end(key)
        return self.native[key]

    @staticmethod
    def summary(points, reference):
        # Subtract BEFORE rounding to float32; a one-voxel edit of a large
        # cloud must not disappear through cancellation of rounded moments.
        p = points.double()
        lo = reference.double().amin(-1, keepdim=True)
        span = (reference.double().amax(-1, keepdim=True) - lo).clamp_min(1.0)
        z = (p - lo) / span
        mean = z.mean(-1)
        std = z.std(-1, unbiased=False)
        return torch.cat(
            (
                mean,
                std,
                z.amin(-1),
                z.amax(-1),
                p.new_full((1, 1), math.log1p(p.shape[-1])),
                z.square().mean((1, 2)).view(1, 1),
                z.norm(dim=1).std(-1, unbiased=False).view(1, 1),
                p.new_full((1, 1), p.shape[-1] / max(reference.shape[-1], 1)),
            ),
            1,
        )

    def action(self, source, debug):
        from models.utils.loss.exact_geometry_reference import integer_keys

        rows = np.asarray(source[0].detach().cpu().T, dtype=np.int64)
        candidates = debug.get("single_plan_shadow_teacher", {}).get("candidates", [])
        remove = []
        add = []
        moves = []
        for c in candidates:
            remove.extend(c.get("remove_coords", []))
            add.extend(c.get("add_coords", []))
            if c.get("operation") == "Adjust":
                moves.extend(
                    (np.asarray(b) - np.asarray(a)).tolist()
                    for a, b in zip(c["remove_coords"], c["add_coords"])
                )
        remove = np.asarray(remove, dtype=np.int64).reshape(-1, 3)
        add = np.asarray(add, dtype=np.int64).reshape(-1, 3)
        # Cancel changes before counting ancestor occupancy transitions.
        rem = set(map(tuple, remove))
        ins = set(map(tuple, add))
        both = rem & ins
        remove = np.asarray(sorted(rem - both), dtype=np.int64).reshape(-1, 3)
        add = np.asarray(sorted(ins - both), dtype=np.int64).reshape(-1, 3)
        self.last_changes = (remove, add)
        n = max(len(rows), 1)
        lower = rows.min(0)
        span = np.maximum(rows.max(0) - lower, 1)
        center = lambda a: ((a.mean(0) - lower) / span if len(a) else np.zeros(3))
        mv = np.asarray(moves, dtype=float).reshape(-1, 3)
        counts = debug["selected_counts"]
        # Percent units keep tiny edits visible beside O(1) context features.
        # This scales INPUTS only; Actual targets and reported rates are intact.
        out = [100.0 * counts[k] / n for k in ("Add", "Prune", "Adjust")]
        out.extend(center(remove))
        out.extend(center(add))
        out.extend(mv.mean(0) if len(mv) else np.zeros(3))
        out.append(float(np.linalg.norm(mv, axis=1).mean()) if len(mv) else 0.0)
        identity = hashlib.sha256(np.ascontiguousarray(rows).view(np.uint8)).digest()
        self.last_source_key = identity
        if identity not in self.parents:
            self.parents[identity] = {
                level: np.unique(integer_keys(rows // (2 ** level)), return_counts=True)
                for level in (1, 2, 3)
            }
            while len(self.parents) > 2:
                self.parents.popitem(last=False)
        for level in (1, 2, 3):
            old, oldcounts = self.parents[identity][level]
            r = integer_keys(remove // 2 ** level)
            a = integer_keys(add // 2 ** level)
            affected = np.union1d(r, a)
            delta = np.zeros(len(affected), dtype=int)
            if len(r):
                np.add.at(delta, np.searchsorted(affected, r), -1)
            if len(a):
                np.add.at(delta, np.searchsorted(affected, a), 1)
            pos = np.searchsorted(old, affected)
            bounded = pos.clip(0, len(old) - 1)
            before = np.where((pos < len(old)) & (old[bounded] == affected), oldcounts[bounded], 0)
            after = before + delta
            out.extend(
                (
                    100.0 * float(((before == 0) & (after > 0)).sum()) / n,
                    100.0 * float(((before > 0) & (after == 0)).sum()) / n,
                    100.0 * float((delta != 0).sum()) / n,
                )
            )
        out.extend((float(np.abs(mv).max()) if len(mv) else 0.0, 100.0 * sum(counts.values()) / n))
        return np.asarray(out, dtype=np.float32)

    def __call__(self, source, edited, debug, args):
        action = self.action(source, debug)
        key = self.last_source_key
        if source.requires_grad or key not in self.source_summaries:
            before = self.summary(source, source)
            if not source.requires_grad:
                self.source_summaries[key] = before.detach().cpu()
                while len(self.source_summaries) > 256:
                    self.source_summaries.popitem(last=False)
        else:
            before = self.source_summaries[key].to(source.device)
        after = self.summary(edited, source)
        obs, main, side, n = self.observation(args)
        overhead = 8 * (
            struct.calcsize("<8sBId3dIQ")
            + 8 * (args.sparsepcgc_scale_ae + args.sparsepcgc_scale_sr)
        )
        total = max(main + side + overhead, 1.0)
        level = int(args.sparsepcgc_scale_ae + args.sparsepcgc_scale_sr)
        local = self.local_context(
            *self.parents[key][level],
            *self.last_changes,
            level,
            args._autonomous_native_context_path,
            total
        )
        scalars = np.r_[
            obs,
            action,
            local,
            math.log1p(total),
            main / total,
            side / total,
            math.log1p(n),
            math.log2(args.sparsepcgc_voxel_size),
            args.sparsepcgc_scale_ae,
            args.sparsepcgc_scale_sr,
        ]
        fraction = max(sum(debug["selected_counts"].values()), 1) / max(source.shape[-1], 1)
        # A per-edited-voxel delta prevents 0.1%-scale actions disappearing
        # numerically behind the almost identical source/edited global moments.
        return torch.cat(
            (before, after, (after - before) / fraction, before.new_tensor(scalars).view(1, -1)), 1
        ).float()


class ConditionalReplay:
    """Bounded, condition-balanced recent + historical reservoir, CPU only."""

    def __init__(self, per_condition=1024, seed=17):
        self.recent = [deque(maxlen=per_condition // 2) for _ in CONDITIONS]
        self.history = [[] for _ in CONDITIONS]
        self.seen = [0] * 6
        self.capacity = max(per_condition // 2, 1)
        self.rng = np.random.RandomState(seed)

    def add(self, c, x, y, identity):
        item = (x.detach().cpu().float().clone(), y.detach().cpu().float().clone(), identity)
        self.recent[c].append(item)
        self.seen[c] += 1
        h = self.history[c]
        if len(h) < self.capacity:
            h.append(item)
        else:
            k = int(self.rng.randint(self.seen[c]))
            if k < self.capacity:
                h[k] = item

    def batch(self, size):
        available = [c for c in range(6) if self.recent[c]]
        if not available:
            return None
        rows = []
        if getattr(self,'balance_voxel',False):
            groups={}
            for c in available:
                for item in self.recent[c]:groups.setdefault((c,item[2].get('voxel_size',1.)),[]).append(item)
            keys=sorted(groups)
            for i in range(size):
                key=keys[i%len(keys)]
                historical=[r for r in self.history[key[0]] if r[2].get('voxel_size',1.)==key[1]]
                pool=groups[key] if i//len(keys)%2==0 or not historical else historical
                rows.append(pool[int(self.rng.randint(len(pool)))])
            return torch.cat([r[0] for r in rows]),torch.cat([r[1] for r in rows])
        for i in range(size):
            c = available[i % len(available)]
            pool = list(self.recent[c]) if i // len(available) % 2 == 0 else self.history[c]
            rows.append(pool[int(self.rng.randint(len(pool)))])
        return torch.cat([r[0] for r in rows]), torch.cat([r[1] for r in rows])


class ConditionalValueTrainer:
    def __init__(self, args, model):
        self.args = args
        self.model = model
        self.replay = ConditionalReplay(
            int(getattr(args, "conditional_replay_per_condition", 1024))
        )
        self.replay.balance_voxel=getattr(args,'conditional_design','previous')=='recovered'
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=float(getattr(args, "conditional_value_lr", 3e-4))
        )
        self.records = [deque(maxlen=256) for _ in CONDITIONS]
        self.calls = 0
        self.last_loss = 0.0
        self.last_grad = 0.0
        self.last_update = 0.0
        self.last_did_update = False
        self.last_post_grad = 0.0
        self.last_grad_rms = 0.0
        self.last_relative_update = 0.0

    def observe(self, features, baseline, mine, geometry, args):
        self.last_did_update = False
        c = condition_index(args)
        den = float(baseline["bit"])
        expected = dict(
            voxel_size=float(args.sparsepcgc_voxel_size),
            scale_ae=int(args.sparsepcgc_scale_ae),
            scale_sr=int(args.sparsepcgc_scale_sr),
        )
        if mine.get("sparsepcgc_condition", expected) != expected:
            raise ValueError(
                "Actual teacher compression condition does not match its paired features"
            )
        total = sum(
            float(mine[key])
            for key in (
                "sparsepcgc_sopa_main_bits",
                "sparsepcgc_slne_bits",
                "sparsepcgc_wrapper_bits",
            )
        )
        if den <= 0 or total != float(mine["file_size"]):
            raise ValueError("Actual stream components do not sum to measured total bits")
        if not args.sparsepcgc_scale_ae and mine["sparsepcgc_slne_bits"] != 0:
            raise ValueError("AE=0 teacher unexpectedly contains SLNE bits")
        if features.shape != (1, FEATURE_DIM) or not bool(torch.isfinite(features).all()):
            raise ValueError("Nonfinite or incompatible paired regression features")
        bmain = float(baseline["sparsepcgc_sopa_main_bits"])
        bside = float(baseline["sparsepcgc_slne_bits"])
        bw = float(baseline["sparsepcgc_wrapper_bits"])
        if self.model.fixed_wrapper and float(mine['sparsepcgc_wrapper_bits'])!=bw:
            raise ValueError('Fixed conditional wrapper identity violated by Actual teacher')
        y = features.new_tensor(
            [
                [
                    100 * (mine["sparsepcgc_sopa_main_bits"] - bmain) / den,
                    100 * (mine["sparsepcgc_slne_bits"] - bside) / den,
                    100 * (mine["sparsepcgc_wrapper_bits"] - bw) / den,
                    150 * float(geometry),
                    100
                    * (
                        mine["sparsepcgc_decoded_d1_mse"] / baseline["sparsepcgc_decoded_d1_mse"]
                        - 1
                    ),
                ]
            ]
        )
        if self.model.include_d2:
            d2=100.*(float(mine['sparsepcgc_decoded_d2_mse'])/float(baseline['sparsepcgc_decoded_d2_mse'])-1.)
            y=torch.cat((y,y.new_tensor([[d2]])),dim=1)
        # PRE-update predictions give an honest online/prequential metric.
        with torch.no_grad():
            pred = self.model.components(features.detach())
        self.records[c].append((pred.cpu().numpy()[0], y.cpu().numpy()[0]))
        if self.model.include_d2:
            target=args._conditional_rd_result
            y=torch.cat((y,y.new_tensor([[float(target.get('reference_relative_cost',target['cost']))]])),dim=1)
        identity = dict(
            frame=str(args._current_input_file),
            condition=c,
            voxel_size=float(args.sparsepcgc_voxel_size),
            step=int(args._global_train_step),
            baseline_bits=den,
            mine_bits=mine["file_size"],
            native_observation=str(getattr(args, "_autonomous_native_context_path", "")),
        )
        self.replay.add(c, features, y, identity)
        self.calls += 1
        interval = max(int(getattr(args, "conditional_value_update_interval", 1)), 1)
        if self.calls == 1 or self.calls % interval == 0:
            self.last_did_update = True
            batch = self.replay.batch(int(getattr(args, "conditional_value_batch_size", 48)))
            x, target = (v.to(features.device) for v in batch)
            self.model.requires_grad_(True)
            self.optimizer.zero_grad(set_to_none=True)
            fit_total=getattr(args,'conditional_value_rate_fit','components')=='head_total'
            if fit_total:prediction,rate_prediction=self.model.components(x,rate_fit=True)
            else:prediction = self.model.components(x)
            state_target = torch.stack(
                (target[:, :3].sum(1), target[:, 3], target[:, 4].clamp_min(0)), 1
            )
            loss = F.smooth_l1_loss(prediction, target[:,:prediction.shape[1]], beta=1.0) + F.smooth_l1_loss(
                self.model.state_value(x), state_target, beta=1.0
            )
            if fit_total:
                loss=loss+float(getattr(args,'conditional_value_total_mse_weight',.02))*F.mse_loss(
                    rate_prediction[:,:3].sum(1),target[:,:3].sum(1))
            if self.model.include_d2:loss=loss+F.smooth_l1_loss(self.model.rd_state_value(x).flatten(),target[:,-1],beta=1.)
            before = [p.detach().clone() for p in self.model.parameters()]
            loss.backward()
            self.last_grad = float(torch.nn.utils.clip_grad_norm_(self.model.parameters(), 10.0))
            self.last_post_grad = math.sqrt(
                sum(
                    float(p.grad.detach().double().square().sum())
                    for p in self.model.parameters()
                    if p.grad is not None
                )
            )
            self.last_grad_rms = self.last_post_grad / math.sqrt(
                sum(p.numel() for p in self.model.parameters())
            )
            self.optimizer.step()
            self.model.regression_updates.add_(1)
            self.last_update = math.sqrt(
                sum(
                    float((p.detach() - q).double().square().sum())
                    for p, q in zip(self.model.parameters(), before)
                )
            )
            size = math.sqrt(sum(float(p.double().square().sum()) for p in before))
            self.last_relative_update = self.last_update / max(size, 1e-12)
            self.model.requires_grad_(False)
            self.optimizer.zero_grad(set_to_none=True)
            self.last_loss = float(loss.detach())
        return self.last_loss

    def state_dict(self):
        return dict(
            replay=self.replay, records=self.records, calls=self.calls, last_loss=self.last_loss
        )

    def load_state_dict(self, state):
        self.replay = state["replay"]
        self.records = state["records"]
        self.calls = int(state["calls"])
        self.last_loss = float(state["last_loss"])

    def metrics(self):
        result = {}
        for c, rows in enumerate(self.records):
            if not rows:
                continue
            pred = np.asarray([r[0] for r in rows])
            target = np.asarray([r[1] for r in rows])
            a, b = pred[:, :3].sum(1), target[:, :3].sum(1)
            corr = (
                float(np.corrcoef(a, b)[0, 1])
                if len(a) > 2 and a.std() > 1e-8 and b.std() > 1e-8
                else None
            )
            # Ranking is restricted to an exact same input/condition in a
            # separate calibration experiment; online cross-frame ranks are invalid.
            result[str(CONDITIONS[c])] = dict(
                n=len(rows),
                mae=float(np.abs(a - b).mean()),
                correlation=corr,
                sign_accuracy=float(((a < 0) == (b < 0)).mean()),
                component_mae=np.abs(pred - target).mean(0).tolist(),
                ranking_accuracy=None,
                ranking_reason="requires matched same-frame action pairs",
            )
            component_correlations=[]
            for j in range(target.shape[1]):
                component_correlations.append(float(np.corrcoef(pred[:,j],target[:,j])[0,1])
                    if len(rows)>2 and pred[:,j].std()>1e-8 and target[:,j].std()>1e-8 else None)
            result[str(CONDITIONS[c])]['component_correlations']=component_correlations
            # Same MODEL VERSION, exact input/condition/native observation.
            # This is an in-buffer fit diagnostic, NOT held-out rank accuracy.
            recent=list(self.replay.recent[c])[-64:]
            if len(recent)>1:
                device=next(self.model.parameters()).device
                with torch.no_grad():scores=self.model.components(torch.cat([r[0] for r in recent]).to(device))[:,:3].sum(1).cpu().numpy()
                truth=np.asarray([r[1][0,:3].sum().item() for r in recent])
                pairs=[]
                for i in range(len(recent)):
                    for j in range(i):
                        x,y=recent[i][2],recent[j][2]
                        if (x['frame'],x['native_observation'])==(y['frame'],y['native_observation']) and abs(truth[i]-truth[j])>1e-9:
                            pairs.append((scores[i]-scores[j])*(truth[i]-truth[j])>0)
                result[str(CONDITIONS[c])]['in_buffer_matched_pairs']=len(pairs)
                result[str(CONDITIONS[c])]['in_buffer_matched_ranking']=float(np.mean(pairs)) if pairs else None
        return result
