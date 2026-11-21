"""Condition-local exposure, adaptive allocation and measured search references.

References are training observations only. They never replace an executed
action and are never read by greedy evaluation. Bad plans may be exploration
origins, never fabricated profitable labels.
"""
from collections import OrderedDict, deque
import json
import zlib
import numpy as np


class ConditionalProgress:
    def __init__(self):
        self.counts = [0] * 6
        self.optimizer_updates = [0] * 6
        self.costs = [deque(maxlen=256) for _ in range(6)]
        self.discoveries = [0] * 6
        self.reference_improvements = [0] * 6
        self.validation = [None] * 6
        self.references = OrderedDict()
        self.validation_best = [float("inf")] * 6
        self.bad_checks = [0] * 6
        self.lr_factors = [1.0] * 6
        self.shared_lr_factor = 1.0

    def distribution(self):
        scale=float(getattr(self,'priority_cost_scale',1.))
        priority = np.asarray(
            [
                1.0
                + max(
                    (float(np.mean(v))*scale) if v else 3.0,
                    float((self.validation[c] or {}).get("relative_fixed_objective")
                          if (self.validation[c] or {}).get("relative_fixed_objective") is not None
                          else ((self.validation[c] or {}).get("fixed_objective") or 0.0))*scale,
                    0.0,
                )
                for c, v in enumerate(self.costs)
            ]
        )
        priority = np.sqrt(priority)
        updates = np.asarray(self.optimizer_updates, dtype=float)
        priority *= np.sqrt((updates.max() + 1.0) / (updates + 1.0))
        priority *= np.sqrt(2.0 - np.asarray(self.discoveries) / np.maximum(self.counts, 1))
        return 0.5 / 6.0 + 0.5 * priority / priority.sum()

    def stage(self, c, args, training):
        if not training:
            return dict(enabled=False, progress=0.0, strength=0.0)
        broad = max(int(getattr(args, "conditional_broad_observations", 1200)), 1)
        refine = max(int(getattr(args, "conditional_refine_observations", 3600)), 1)
        updates=self.optimizer_updates[c]
        if getattr(args,'conditional_design','previous')=='recovered':
            key=(int(args.sparsepcgc_scale_ae),int(args.sparsepcgc_scale_sr),float(args.sparsepcgc_voxel_size))
            updates=getattr(self,'triple_updates',{}).get(key,0)
            # The original exposure budget was per AE/SR family. Divide that
            # budget among the configured voxel settings, then count REAL
            # local updates; a newly introduced setting never inherits a
            # mature/global clock and never needs 6x the family's old budget.
            settings=max(len(getattr(args,'conditional_voxel_sizes',[1.])),1)
            broad=max(int(np.ceil(broad/settings)),1)
            refine=max(int(np.ceil(refine/settings)),1)
        u = float(np.clip((updates - broad) / refine, 0.0, 1.0))
        return dict(
            enabled=True,
            progress=u,
            strength=0.95 * u * u * (3 - 2 * u),
            condition_observations=self.counts[c],
            condition_optimizer_updates=updates,
            episode_position=getattr(args, "_global_train_step", 0)
            / max(getattr(args, "_fixed_episode_steps", 100), 1)
            + 1,
            broad_episodes=6 * broad / max(getattr(args, "_fixed_episode_steps", 100), 1),
            local_episodes=6 * refine / max(getattr(args, "_fixed_episode_steps", 100), 1),
            episode_lengths_are_uniform_allocation_estimates=True,
        )

    @staticmethod
    def key(args, c):
        # The native observation name fingerprints GT + codec weights/settings.
        from pathlib import Path

        native = Path(getattr(args, "_autonomous_native_context_path", "")).name
        return (str(args._current_input_file), c, float(args.sparsepcgc_voxel_size), native)

    def observe(self, args, debug, actual, geometry, penalty):
        from models.modules.conditional_plan_value import condition_index

        c = condition_index(args)
        self.counts[c] += 1
        cost = (
            float(args.w_com) * actual
            + float(args.cp_lambda_geom)
            * max(geometry - float(getattr(args, "cp_tau_geom", 0.0)), 0.0)
            + float(getattr(args, "conditional_decoded_quality_weight", 1.0)) * penalty
        )
        rd=getattr(args,'_conditional_rd_result',None) if getattr(args,'conditional_rd_mode','legacy')!='legacy' else None
        if rd is not None:
            from .conditional_rd_objective import training_scale
            self.priority_cost_scale=training_scale(args)
            cost=float(rd['cost'])
            if rd['mode']=='rate_aux':
                cost=float(rd.get('reference_relative_cost',cost))
                penalty=0. if rd['rd_reference']['available'] and rd.get('reference_relative_rd',rd['rd_loss'])<=0 else 1.
            else:penalty=0. if rd['quality_ok'] else max(max(rd['quality_violation']),1e-30)
        self.costs[c].append(cost)
        if getattr(args,'conditional_design','previous')=='recovered':
            if not hasattr(self,'triple_observations'):self.triple_observations={};self.triple_costs={}
            triple=(int(args.sparsepcgc_scale_ae),int(args.sparsepcgc_scale_sr),float(args.sparsepcgc_voxel_size))
            self.triple_observations[triple]=self.triple_observations.get(triple,0)+1
            self.triple_costs.setdefault(triple,deque(maxlen=256)).append(cost)
        if actual < 0.0 and cost < 0.0 and penalty == 0.0:
            self.discoveries[c] += 1
        key = self.key(args, c)
        old = self.references.get(key)
        if old is not None and rd is not None and rd['mode']!='rate_aux' and old.get('rd_components'):
            comp=old['rd_components']
            old['cost']=comp['rd_loss']+comp['geometry_cost']+float(np.dot(rd['dual'],np.maximum(comp['quality_violation'],0.)))
        # A complete measured action is an exploratory state, even when
        # its current total RD remains positive. This is NOT self-imitation.
        if old is None or cost < old["cost"]:
            self.references[key] = dict(
                cost=cost,
                compression=actual,
                geometry=geometry,
                rd_components=({k:rd[k] for k in ('rd_loss','geometry_cost','quality_violation')} if rd is not None and rd['mode']!='rate_aux' else None),
                packed_action=zlib.compress(
                    json.dumps(debug["_joint_action"], separators=(",", ":")).encode(), 1
                ),
            )
            self.reference_improvements[c] += 1
        self.references.move_to_end(key)
        while (
            len(self.references) > 600
            or sum(len(r["packed_action"]) for r in self.references.values()) > 32 * 1024 ** 2
        ):
            self.references.popitem(last=False)

    def validation_update(self, c, result, args):
        self.validation[c] = dict(result)
        value = result.get('relative_fixed_objective')
        if value is None:value=result.get("fixed_objective")
        if value is None:
            return
        tolerance=0.02
        if getattr(args,'conditional_rd_mode','legacy')!='legacy':
            from .conditional_rd_objective import training_scale
            tolerance/=training_scale(args)
        if value < self.validation_best[c] - tolerance:
            self.validation_best[c] = value
            self.bad_checks[c] = 0
        elif self.optimizer_updates[c] >= int(args.conditional_broad_observations):
            self.bad_checks[c] += 1
        if self.bad_checks[c] >= 12:
            self.lr_factors[c] = max(self.lr_factors[c] * 0.5, 0.1)
            self.bad_checks[c] = 0

    def apply_learning_rates(self, optimizer, args):
        self.shared_lr_factor = max(self.lr_factors)
        for group in optimizer.param_groups:
            name = group.get("name", "")
            if name.startswith("conditional_") and "_c" in name:
                c = int(name.rsplit("_c", 1)[1])
                scale = 0.01 if "amount" in name else 0.1
                group["lr"] = max(
                    float(args.lr) * scale * self.lr_factors[c], float(args.min_main_lr) * scale
                )
            else:
                original = group.setdefault("conditional_initial_lr", float(group["lr"]))
                floor = original * min(float(args.min_main_lr) / max(float(args.lr), 1e-12), 1.0)
                group["lr"] = max(original * self.shared_lr_factor, floor)


def progress(args):
    value = getattr(args, "_conditional_progress", None)
    if value is None:
        value = ConditionalProgress()
        args._conditional_progress = value
    if not hasattr(value, "optimizer_updates"):
        value.optimizer_updates = [0] * 6  # Unknown old updates must not shorten exploration.
    if not hasattr(value, "reference_improvements"):
        value.reference_improvements = list(value.discoveries)
        value.discoveries = [0] * 6  # Old counters did not certify profitable plans.
    return value


def neighbourhood(args, exact, training, candidate_ids):
    from models.modules.conditional_plan_value import condition_index

    c = condition_index(args)
    tracker = progress(args)
    stage = tracker.stage(c, args, training)
    result = dict(stage=stage, active=False, reason="condition_broad_or_missing_reference")
    if bool(getattr(args,'conditional_joint_actor',False)):
        # Base-prefix IDs do not describe an interleaved occupancy Plan.
        # Never steer the new actor with a legacy, unexecuted incumbent.
        result['reason']='joint_actor_uses_learned_state_not_legacy_prefix_reference'
        return result
    if not training or stage["strength"] <= 0:
        return result
    old = tracker.references.get(tracker.key(args, c))
    if old is None:
        return result
    old = dict(old, action=json.loads(zlib.decompress(old["packed_action"])))
    pools = (
        exact.get("operation_edit_units")
        or exact.get("operation_candidate_shortlists")
        or exact.get("ranked_candidate_pools")
    )
    indices = {}
    for op in ("Add", "Prune", "Adjust"):
        names = (
            candidate_ids[op]
            if candidate_ids is not None
            else [r["candidate_id"] for r in pools[op]]
        )
        lookup = {name: i for i, name in enumerate(names)}
        indices[op] = [
            lookup[name] for name in old["action"]["where_prefix_ids"][op] if name in lookup
        ]
    result.update(
        active=True,
        reason="past_measured_complete_plan_exploration_only",
        best=old,
        prefix_indices=indices,
    )
    return result
