"""Training-split counterfactual Actual study; never an inference selector."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from experiments.route10.proposal import Decision
from experiments.route10.preview import geometry
from experiments.route9.run import atomic_json
from experiments.route9.array_ops import unique_rows
from experiments.route9_count_joint.collect import signature
from experiments.route9_d1_geometry.measure import decoded
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_precision.study import compare
from experiments.route8.rd import curves
from .data import Corpus, SOURCE
from .proposal import Space
from .run import INITIAL


class Controlled(Decision):
    """Diagnostic interventions have no policy-gradient probability claim."""
    def __init__(self, actor, seed, family, amount, level):
        super().__init__(actor, torch.Generator().manual_seed(seed), 0., 1., greedy=True)
        self.family, self.amount, self.level = family, amount, level

    def pick(self, head, features):
        if head == 'family':
            matches = [i for i,f in enumerate(features)
                       if not f[13] and bool(f[1]) == (self.family == 'restore')]
            if not matches:
                raise ValueError('Requested family is unavailable')
            return matches[0]
        if head in ('amount','scale'):
            col, target = (4,self.amount/4) if head=='amount' else (0,self.level/6)
            return int(np.argmin([abs(f[col]-target) for f in features]))
        return super().pick(head,features)


def features(state, row):
    reference = get_grid(state.anchor)*state.q
    origin = np.asarray(state.record['entry']['origin'])
    before = geometry(reference, decoded(state.anchor), state.q)
    after = geometry(reference, decoded(row)-origin, state.q)
    return dict(bits=row['bits'], rate=float(100*np.log(row['bits']/state.anchor['bits'])),
                order=row['actual']['low'],geometry=(100*np.log((after+1)/(before+1))).tolist())


def structure(points):
    return [len(unique_rows(points//2**level)) for level in range(8)]


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reuse',type=Path,nargs='*',default=[])
    p.add_argument('--budget',type=int,default=64)
    p.add_argument('--widths',type=float,nargs='+',default=[1.75,3.])
    p.add_argument('--wide',action='store_true',help='Additional lower-scale, high-Amount diagnostic')
    p.add_argument('--series',nargs='+',default=['loot','david'])
    a=p.parse_args(argv)
    a.root.mkdir(parents=True,exist_ok=True)
    from experiments.route10.learning import Learner
    learner=Learner(247,5e-5)
    weights=torch.load(INITIAL,map_location='cpu')
    learner.actor.load_state_dict(weights['actor'],strict=True)
    learner.scorer.load_state_dict(weights['scorer'],strict=True)
    corpus=Corpus(a.root,a.budget,reuse=a.reuse)
    results=[]
    try:
        for name in a.series:
            if name not in {**corpus.groups['train'],**corpus.groups['calibration']}:
                p.error('Only research training/calibration series are allowed')
            for q in a.widths:
                state=corpus.state(name,q,247)
                original=get_grid(state.anchor)
                with np.load(state.anchor['actual']['native_context']) as ctx:
                    context=(ctx['coords'],ctx['probability'])
                specifications=[('A1',False,3.,'merge',1,4),('A1',False,3.,'merge',4,4)]
                specifications += [('A2',True,r,'restore',1,4) for r in (1.5,3.,5.)]
                specifications += [('A3',True,3.,'merge',n,4) for n in (4,8,16,32)]
                specifications += [('A3',True,3.,'merge',8,6),('A3',True,3.,'restore',8,4)]
                if a.wide:
                    specifications=[('A3-wide',True,3.,'merge',n,l)
                                    for l,n in ((2,16),(2,32),(2,64),(3,32))]
                spaces={}
                # Freeze all proposals before any Actual results are observed.
                proposals=[]
                for variant,expanded,radius,family,amount,level in specifications:
                    key=(expanded,radius)
                    if key not in spaces:
                        spaces[key]=Space(original,original,context,np.asarray(state.sig['origin']),
                                          q,state.anchor['bits'],247,expanded=expanded,
                                          amounts=(1,2,4,8,16,32,64),restore_radius=radius)
                    start=time.perf_counter()
                    try:
                        value=spaces[key].propose(Controlled(learner.actor,247,family,amount,level),allow_keep=False)
                    except ValueError as error:
                        if 'family is unavailable' not in str(error): raise
                        continue
                    if value is not None:
                        proposals.append((variant,radius,amount,level,value,time.perf_counter()-start))
                for variant,radius,amount,level,(points,plan,x),proposal_seconds in proposals:
                    if len(unique_rows(points))!=len(points) or structure(points)[:2]!=structure(original)[:2]:
                        raise ValueError('Illegal or count-changing move')
                    env=corpus.envs.get(state.record)
                    env.frame.base,env.ready,env.v=state.gt,True,q
                    start=time.perf_counter();used=corpus.budget.used
                    row=env.encode(points)
                    elapsed=time.perf_counter()-start
                    if signature(row)['counts']!=state.sig['counts']:
                        raise ValueError('Actual N0/N1 changed')
                    evidence=features(state,row)
                    axes=compare(state.gt,state.anchor,row)
                    prediction=learner.scorer(evidence,x).detach().tolist()
                    item=dict(series=name,q=q,variant=variant,radius=radius,
                              requested_amount=amount,requested_level=level,plan=plan,row=row,
                              axes=axes,prediction=prediction,features=x,evidence=evidence,structure=structure(points),
                              base_structure=structure(original),proposal_seconds=proposal_seconds,
                              actual_seconds=elapsed,new_actual=corpus.budget.used-used,
                              id=corpus.space_digest(state,points))
                    results.append(item)
                    with (a.root/'candidates.jsonl').open('a') as f:
                        f.write(json.dumps(item)+'\n')
                    print(name,q,variant,plan['family'],plan['amount'],axes,flush=True)
        atomic_json(a.root/'candidates.json',results)
    finally:
        corpus.close()


if __name__=='__main__':
    main()
