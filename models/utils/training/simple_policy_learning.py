"""Actual on-policy update and explicitly separate profitable-latent replay.

The profitable-action likelihood replay is NOT an on-policy score estimator. It contains only
executed training actions, never evaluation frames, and is not loaded by the
inference Network. Replay labels whose RD bank changed are discarded. The
state-only baseline regresses the fresh observation, not old policy returns.
"""
from collections import deque
from pathlib import Path
import math
import numpy as np
import torch
from torch.nn import functional as F


def curve_stamp(path):
    if not path or not Path(path).is_file():
        return None
    stat = Path(path).stat()
    return (str(Path(path).resolve()), stat.st_mtime_ns, stat.st_size)


def norm(values):
    return math.sqrt(sum(float(v.detach().double().square().sum()) for v in values if v is not None))


def operation_norms(values):
    result = {}
    for i, op in enumerate(('Add', 'Prune', 'Adjust')):
        local = 'where_head.native_gain' in values
        where = [v[i:i+1] if local else v[i*(len(v)//3):(i+1)*(len(v)//3)]
            for n,v in values.items() if n.startswith('where_head.') and v is not None
            and (not local or n in ('where_head.native_gain','where_head.output.weight','where_head.output.bias'))]
        amount = [v[i*(len(v)//3):(i+1)*(len(v)//3)] for n,v in values.items() if n.startswith('amount_head.') and v is not None]
        result[op] = dict(where_l2=norm(where), amount_l2=norm(amount),
            where_rms=norm(where)/math.sqrt(max(sum(v.numel() for v in where), 1)),
            amount_rms=norm(amount)/math.sqrt(max(sum(v.numel() for v in amount), 1)))
    return result


class SimplePolicyLearning:
    def __init__(self, model, args):
        self.model, self.args = model, args
        # C is logged in percent. Use a fixed objective-unit conversion before
        # clipping; otherwise clipping erases most of the sampled reward's
        # magnitude. This scales ALL Actor terms equally and changes no measured
        # objective, action, teacher, or relative auxiliary-loss coefficient.
        requested = float(getattr(args, 'simple_score_unit', 0.))
        # Average over the FIXED latent dimensionality, not a sampled action's
        # active dimension count (which would bias the score estimator).
        dimensions=getattr(model,'score_dimensions',None)
        if dimensions is None:dimensions=model.action_dim
        self.score_unit = requested if requested > 0. else model.value_unit*dimensions
        self.actor_optimizer = torch.optim.Adam(model.actor_parameters(), lr=args.simple_actor_lr)
        self.value_optimizer = torch.optim.Adam(model.value.parameters(), lr=args.simple_critic_lr)
        self.replay = [deque(maxlen=args.simple_replay_per_condition) for _ in range(6)]
        self.updates = [0]*6
        self.first_success=[None]*6
        args._simple_first_success=self.first_success
        self.rng = np.random.RandomState(args.seed+41771)

    def _sample_replay(self):
        pools = []
        for pool in self.replay:
            fresh = [r for r in pool if r['profitable'] and not r.get('invalidated_on_resume',False) and curve_stamp(r['curve']) == r['stamp']]
            if fresh:
                pools.append(fresh)
        if not pools:
            return []
        return [pools[i % len(pools)][self.rng.randint(len(pools[i % len(pools)]))]
                for i in range(self.args.simple_replay_batch)]

    def update(self, action, rd, actual_percent, mine, baseline, frame):
        model, args = self.model, self.args
        params = model.actor_parameters()
        named = dict(model.named_parameters())
        groups = {role:[p for name,p in named.items() if name.startswith(prefix)] for role,prefix in
            dict(Where='where_head.', Amount='amount_head.', Shared='state_encoder.',
                 Condition='condition_offset.', Exploration='log_std').items()}
        known = rd['known_no_edit_reference']
        relative = float(rd['reference_relative_cost'])
        lp = action['log_prob']
        sources = dict(compression=float(args.w_com)*float(actual_percent)*lp,
            geometry=(float(rd['geometry_cost'])-float(args.cp_lambda_geom)*max(float(known['geometry'])-float(args.cp_tau_geom), 0.))*lp,
            rd=float(args.conditional_rd_aux_weight)*(float(rd['rd_loss'])-float(known['rd_loss']))*lp,
            baseline=-action['baseline'].detach()*lp)
        if rd.get('simple_objective')=='matched_rd':
            # Exact algebra: R_matched = C_actual + (R_matched-C_actual).
            # These are score-function cost components, not fictitious
            # derivatives through decoded coordinates or Actual bitstreams.
            sources['geometry']=float(rd['policy_geometry_cost'])*lp
            sources['rd']=(float(rd['policy_rate_cost'])-float(args.w_com)*float(actual_percent)+float(rd['policy_quality_cost']))*lp
        policy = (relative-action['baseline'].detach())*lp
        replay = self._sample_replay()
        imitation = lp*0.
        if replay:
            states = torch.cat([r['state'] for r in replay]).to(next(model.parameters()).device)
            conditions = [r['condition'] for r in replay]
            distribution, _ = model.distribution(states, conditions, [self.updates[c] for c in conditions])
            latent = torch.cat([r['latent'] for r in replay]).to(states.device)
            mask = torch.cat([r['mask'] for r in replay]).to(states.device)
            log_prob = (distribution.regression_log_prob(latent,mask[:,3:]) if hasattr(distribution,'regression_log_prob')
                        else distribution.log_prob(latent, mask[:,3:]))
            profitable = states.new_tensor([r['profitable'] for r in replay], dtype=torch.bool)
            if profitable.any() and args.simple_replay_weight>0:
                # Actual improvement weights this auxiliary regression. It is
                # distinct from the fresh on-policy policy-gradient estimator.
                margins = states.new_tensor([-r['relative_cost'] for r in replay])[profitable]
                weights = (margins/margins.mean().clamp_min(1e-8)).clamp_max(5.).detach()
                imitation = -args.simple_replay_weight*(weights*log_prob[profitable]).sum()/weights.sum()
        sources['profitable_replay'] = imitation
        sources = {name:loss/self.score_unit for name,loss in sources.items()}
        source_norms, source_operations = {}, {}
        flat = [p for ps in groups.values() for p in ps]
        for name, loss in sources.items():
            derivatives = torch.autograd.grad(loss, flat, retain_graph=True, allow_unused=True)
            by_id = {id(p):g for p,g in zip(flat, derivatives)}
            source_norms[name] = {role:norm(by_id[id(p)] for p in ps) for role,ps in groups.items()}
            source_operations[name] = operation_norms({n:by_id.get(id(p)) for n,p in named.items()})
        before = {name:p.detach().clone() for name,p in named.items()}
        self.actor_optimizer.zero_grad(set_to_none=True)
        if action.get('where_logits') is not None:action['where_logits'].grad=None
        ((policy+imitation)/self.score_unit).backward()
        local_where = {}
        if action.get('where_logits') is not None:
            grad=action['where_logits'].grad
            for op,(lo,hi) in action['where_slices'].items():
                g=grad[lo:hi] if grad is not None else None
                local_where[op]=dict(score_gradient_l2=norm([g]),score_gradient_rms=norm([g])/math.sqrt(max(hi-lo,1)),candidate_count=hi-lo)
        operation_pre = operation_norms({n:p.grad for n,p in named.items()})
        pre = {role:norm(p.grad for p in ps) for role,ps in groups.items()}
        total_before = float(torch.nn.utils.clip_grad_norm_(params, 1.))
        if not math.isfinite(total_before):
            raise FloatingPointError('Nonfinite route 3 Actor gradient; update aborted')
        post = {role:norm(p.grad for p in ps) for role,ps in groups.items()}
        operation_post = operation_norms({n:p.grad for n,p in named.items()})
        self.actor_optimizer.step()
        # The state baseline follows the current policy, rather than fitting
        # the old policy's mean return from an oversized replay batch.
        value_prediction = model.value(action['state'].detach()).flatten()
        target = value_prediction.new_tensor([relative/model.value_unit])
        value_loss = F.smooth_l1_loss(value_prediction, target)
        self.value_optimizer.zero_grad(set_to_none=True)
        value_loss.backward()
        value_pre = float(torch.nn.utils.clip_grad_norm_(model.value.parameters(), 1.))
        if not math.isfinite(value_pre):
            raise FloatingPointError('Nonfinite route 3 Value gradient')
        self.value_optimizer.step()
        operation_updates = operation_norms({n:p.detach()-before[n] for n,p in named.items()})
        modules = {}
        for role, ps in groups.items():
            names = [name for name,p in named.items() if any(p is q for q in ps)]
            delta = norm(named[name].detach()-before[name] for name in names)
            size = norm(before[name] for name in names)
            count = sum(p.numel() for p in ps)
            modules[role] = dict(before_clip_l2=pre[role], after_clip_l2=post[role],
                after_clip_rms=post[role]/math.sqrt(max(count, 1)), update_l2=delta,
                relative_update=delta/size if size else None)
        value_names = [n for n in named if n.startswith('value.')]
        value_delta = norm(named[n].detach()-before[n] for n in value_names)
        value_size = norm(before[n] for n in value_names)
        value_post = norm(p.grad for p in model.value.parameters())
        modules['Value'] = dict(before_clip_l2=value_pre, after_clip_l2=value_post,
            after_clip_rms=value_post/math.sqrt(sum(p.numel() for p in model.value.parameters())),
            update_l2=value_delta, relative_update=value_delta/value_size if value_size else None)
        curve = rd['rd_reference'].get('curve')
        quality_safe = all(float(mine['sparsepcgc_decoded_'+m+'_mse'])<=float(baseline['sparsepcgc_decoded_'+m+'_mse']) for m in ('d1','d2'))
        profitable = bool((actual_percent<0 or rd.get('simple_objective')=='matched_rd') and relative<0 and (
            rd['reference_relative_rd']<0 if rd['rd_reference']['available'] else quality_safe))
        if profitable:
            if self.first_success[action['condition']] is None:self.first_success[action['condition']]=self.updates[action['condition']]
            self.replay[action['condition']].append(dict(state=action['state'].detach().cpu(),
                condition=action['condition'], latent=action['latent'].detach().cpu(),
                mask=action['mask'].detach().cpu(), relative_cost=relative, profitable=profitable,
                frame=str(frame), curve=curve, stamp=curve_stamp(curve)))
        self.updates[action['condition']] += 1
        return dict(source_gradient_l2=source_norms, source_operation_gradients=source_operations, modules=modules,local_where=local_where,
            operations_before_clip=operation_pre, operations_after_clip=operation_post, operation_updates=operation_updates,
            actor_gradient_l2=total_before, actor_clipped=total_before>1.,
            value_gradient_l2=value_pre, value_loss=float(value_loss.detach()),
            value_mae=float((value_prediction.detach()-target).abs().mean())*model.value_unit,
            value_regression_unit=model.value_unit,
            first_success_updates=list(self.first_success),
            actor_score_unit=self.score_unit, optimized_actor_loss=float(((policy+imitation)/self.score_unit).detach()),
            advantage=relative-float(action['baseline'].detach()), policy_loss=float(policy.detach()),
            imitation_loss=float(imitation.detach()), profitable=profitable,
            replay_batch=len(replay), profitable_replay=sum(r['profitable'] for r in replay))

    def state_dict(self):
        return dict(actor=self.actor_optimizer.state_dict(), value=self.value_optimizer.state_dict(),
            replay=[list(r) for r in self.replay], updates=self.updates, first_success=self.first_success,rng=self.rng.get_state())

    def load_state_dict(self, state):
        self.actor_optimizer.load_state_dict(state['actor'])
        self.value_optimizer.load_state_dict(state['value'])
        self.updates = list(state['updates'])
        self.first_success=list(state.get('first_success',[None]*6))
        self.args._simple_first_success=self.first_success
        self.replay = [deque(r, maxlen=self.args.simple_replay_per_condition) for r in state['replay']]
        self.rng.set_state(state['rng'])
