"""Exploration settles by the planned midpoint; metrics are never transformed."""
import math
from experiments.route10.learning import curriculum

def schedule(step,cfg):
    if cfg.get('schedule_profile')!='half':
        return curriculum(step,max(1,cfg['horizon']-1),[],cfg['exploration'])
    ratio=min(1.,max(0.,step/max(1,cfg['horizon']-1)))
    fraction=cfg.get('exploration_settle',.5)
    t=min(1.,ratio/fraction)
    # Smooth at both ends; decay continues through the first half.
    blend=.5*(1+math.cos(math.pi*t))
    epsilon=cfg.get('epsilon_floor',.08)+(cfg['exploration']-cfg.get('epsilon_floor',.08))*blend
    temperature=.8+.55*blend
    if cfg.get('cf_greedy_prefix') and cfg.get('lock_first_exploration'):
        # Greedy generation ignores temperature. Log the actual CF target
        # temperature instead of an unused annealing value.
        temperature=cfg.get('cf_temperature',1.)
    phase=1+sum(ratio>=v for v in (.2*fraction,.6*fraction,fraction))
    lr_scale=1. if ratio<=fraction else 1.-.6*(ratio-fraction)/(1-fraction)
    return phase,epsilon,temperature,lr_scale
