"""Action-independent control variates and boundary-aware physical-BD supervision.

No measured reward is rescaled, clipped or fabricated. The baseline is read
before its current sample is inserted, and is part of the saved baselines state.
"""
import math
import torch
from experiments.route12.bd_objective import measured, WIDTHS


def rate_factor(cycle, horizon, floor=.2):
    progress = min(1., max(0., (cycle / max(1, horizon - 1) - .25) / .75))
    return floor + (1 - floor) * (.5 + .5 * math.cos(math.pi * progress))


def configure_optimizers(opts, model, args):
    """Separate scorer adaptation from sampled policy updates; no new parameters."""
    opt = opts['second']
    scorer_ids = {id(p) for p in model.second['scorer'].parameters()}
    scorer = [p for g in opt.param_groups for p in g['params'] if id(p) in scorer_ids]
    for group in opt.param_groups:
        group['params'] = [p for p in group['params'] if id(p) not in scorer_ids]
        group['lr_scale'] = 1.
    opt.add_param_group(dict(params=scorer, lr=args.second_lr * args.scorer_lr_scale,
                            lr_scale=args.scorer_lr_scale))


def prepare_rates(cfg, opts, args, cycle):
    factor = rate_factor(cycle, args.horizon_curves, args.lr_floor)
    cfg['first_lr'] = args.first_lr * factor
    cfg['second_lr'] = args.second_lr * factor
    if 'observer' in opts:
        for g, lr in zip(opts['observer'].param_groups,
                         (args.observer_lr, args.adapter_lr, args.encoder_lr)):
            g['lr'] = lr * factor
    return factor


def controlled_policy_loss(data, first, second, baselines, name, alpha=.2):
    """Exact score estimator with previous, exogenous-coin-stratified baselines.

    Independent q streams and no within-curve updates are inherited contracts.
    Conditioning on fixed-probability exploration coins is valid; conditioning
    on sampled Amount, location, rejection count or measured reward is NOT used.
    """
    memory = baselines.setdefault('_report46_control_variates', {})
    terms = []; audit = []; pending = []
    for i, (q, point, a, b, lp1, lp2) in enumerate(zip(
            WIDTHS, data['details'], first, second, data['first_logps'], data['second_logps'])):
        coins = tuple(bool(point.get(k, False)) for k in (
            'observer_sampled', 'first_exploration_branch', 'proposal_exploration_branch'))
        keys = [str((name, q, coins, stage)) for stage in ('first', 'second')]
        previous = [memory.get(k, dict(mean=0., count=0)) for k in keys]
        ca, cb = a - previous[0]['mean'], b - previous[1]['mean']
        terms.append(ca * lp1 + cb * lp2)
        for k, old, sample in zip(keys, previous, (a, b)):
            pending.append((k, dict(mean=(1-alpha)*old['mean'] + alpha*sample,
                                   count=old['count']+1)))
        audit.append(dict(q=q, exogenous_coins=coins, first_raw=a, second_raw=b,
                          first_baseline=previous[0]['mean'], second_baseline=previous[1]['mean'],
                          first_centered=ca, second_centered=cb,
                          previous_counts=[v['count'] for v in previous]))
    # All values above used only history from earlier complete transactions.
    memory.update(pending)
    return torch.stack(terms).sum(), audit


def scorer_losses(scorer, base, selected, points):
    """Same physical whole-curve labels, plus explicit Keep/sign boundaries.

    The old gap-weighted softplus shrank already small BD gaps a second time.
    Pairwise logistic now uses a declared 0.1 percentage-point temperature and
    equal measured pair weights. The zero Keep score is an actual boundary.
    No replayed policy likelihood or synthetic RD point is used.
    """
    zero = next(scorer.parameters()).sum()*0.
    huber=[]; ranking=[]; signs=[]; audit=[]; tau=.1
    for i, (anchor, options) in enumerate(points):
        keep=list(selected); keep[i]=dict(anchor, voxel_size=WIDTHS[i])
        try: k=measured(base, keep)
        except ValueError as error:
            audit.append(dict(q=WIDTHS[i], invalid_keep=str(error))); continue
        predictions=[zero.new_zeros(2)]; targets=[zero.new_zeros(2)]; entries=[]
        for option, row in options:
            trial=list(selected); trial[i]=dict(row, voxel_size=WIDTHS[i])
            try: v=measured(base, trial)
            except ValueError as error:
                entries.append(dict(id=option['id'], invalid=str(error))); continue
            pred=scorer(option['features'], option['x'])
            target=pred.new_tensor([k['d1']-v['d1'], k['d2']-v['d2']])
            huber.append(torch.nn.functional.smooth_l1_loss(pred,target))
            active=target.abs()>1e-8
            if bool(active.any()):
                signs.append(tau*torch.nn.functional.softplus(
                    -target[active].sign()*pred[active]/tau).mean())
            predictions.append(pred); targets.append(target)
            entries.append(dict(id=option['id'], d1=v['d1'], d2=v['d2'], j_bd=v['j_bd'],
                                true_gains=target.tolist(), predicted_gains=pred.detach().tolist(),
                                both_improve=bool((target>0).all())))
        scores=torch.stack(predictions).min(1).values
        truth=torch.stack(targets).min(1).values
        for a in range(len(scores)):
            for b in range(len(scores)):
                if float(truth[a]-truth[b])>1e-8:
                    ranking.append(tau*torch.nn.functional.softplus((scores[b]-scores[a])/tau))
        audit.append(dict(q=WIDTHS[i], keep_bd={s:k[s] for s in ('d1','d2','j_bd')}, candidates=entries))
    h=torch.stack(huber).mean() if huber else zero
    s=torch.stack(signs).mean() if signs else zero
    return h+.25*s, torch.stack(ranking).mean() if ranking else zero, audit
