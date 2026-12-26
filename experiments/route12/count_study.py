"""Diagnostic-only Count ablation on unedited training inputs, not a policy."""
import argparse
import json
from pathlib import Path
import time
import numpy as np
from .data import Corpus
from experiments.route9_count_joint.collect import realize, verify_grid, signature
from experiments.route9_rd_explore.run import get_grid
from experiments.route9_precision.study import compare
from experiments.route9.run import atomic_json


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--reuse',type=Path,nargs='*',default=[])
    p.add_argument('--budget',type=int,default=24)
    a=p.parse_args(argv);a.root.mkdir(parents=True,exist_ok=True)
    corpus=Corpus(a.root,a.budget,reuse=a.reuse)
    results=[]
    try:
        for name in ('loot','david'):
            for q in (1.75,3.):
                state=corpus.state(name,q,247)
                original=get_grid(state.anchor)
                before=signature(state.anchor)
                for r0,r1 in ((.9925,1.),(1.,.996),(1.0075,1.004),(.96,.86),(1.,.86),(1.04,.86)):
                    targets=[round(r0*state.anchor['n0']),round(r1*state.anchor['n1'])]
                    start=time.perf_counter()
                    points=realize(original,*targets)
                    if points is None:
                        results.append(dict(series=name,q=q,ratio=[r0,r1],status='unrealizable'))
                        continue
                    edits=verify_grid(original,points,*targets)
                    env=corpus.envs.get(state.record)
                    env.frame.base,env.ready,env.v=state.gt,True,q
                    used=corpus.budget.used
                    row=env.encode(points);after=signature(row)
                    if before['main']!=after['main'] or before['ordered_x2']!=after['ordered_x2']:
                        raise ValueError('Count changed X2 or main stream')
                    if after['counts']!=targets:raise ValueError('Side counts disagree')
                    axes=compare(state.gt,state.anchor,row)
                    item=dict(series=name,q=q,ratio=[r0,r1],targets=targets,edits=edits,
                              row=row,axes=axes,main_fixed=True,ordered_x2_fixed=True,
                              seconds=time.perf_counter()-start,new_actual=corpus.budget.used-used)
                    results.append(item)
                    with (a.root/'count.jsonl').open('a') as f:f.write(json.dumps(item)+'\n')
                    print(name,q,targets,axes,flush=True)
        atomic_json(a.root/'count.json',results)
    finally:corpus.close()


if __name__=='__main__':main()
