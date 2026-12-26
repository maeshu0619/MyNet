"""Update-zero Forward and Plan-algebra equivalence audit, NOT final Route12.

This deliberately retains legacy intermediate observations. Its counters expose
that limitation; training/production modes are not provided for this reference.
"""
import argparse
from pathlib import Path
import time
import json
import hashlib
import numpy as np
import torch

from experiments.route11.inherited_input import Corpus
from experiments.route11.inherited_policy import Models
from experiments.route11.inherited_run import ORIGINAL, AnchorPreview, result_row, fingerprint
from experiments.route10.data import State
from experiments.route10.evaluation import candidates,choose
from experiments.route10.unified_replay import grid
from experiments.route9.run import atomic_json
from experiments.route9_rd_explore.run import get_grid
from experiments.route9.array_ops import unique_rows
from experiments.route9.fast_environment import digest
from experiments.route8.rd import curves
from utils.bdrate.io import sha256
from .plan import Plan,Hierarchy


class ForwardAudit:
    def __init__(self,model):
        self.mode='other';self.events={}
        self.handles=[]
        for name,module in model.first.named_modules():
            if name and not name.startswith('observation') and not list(module.children()):
                self.handles.append(module.register_forward_hook(self.hook(name)))
        live=model.first_forward;reference=model.foundation.setup
        def first(*args,**kwargs):
            self.mode='live'
            try:return live(*args,**kwargs)
            finally:self.mode='other'
        def old(*args,**kwargs):
            self.mode='reference'
            try:return reference(*args,**kwargs)
            # result_row subsequently runs the old local Actor/Selector outside
            # Foundation.setup. Keep that verification window open as well.
            finally:self.mode='reference'
        model.first_forward=first;model.foundation.setup=old

    @staticmethod
    def fingerprint(value):
        h=hashlib.sha256()
        def visit(x):
            if torch.is_tensor(x):
                h.update(str((tuple(x.shape),str(x.dtype))).encode())
                h.update(x.detach().cpu().contiguous().numpy().tobytes())
            elif isinstance(x,(tuple,list)):
                for v in x:visit(v)
            else:h.update(repr(x).encode())
        visit(value);return h.hexdigest()

    def hook(self,name):
        def record(module,inputs,outputs):
            if self.mode in ('live','reference'):
                self.events.setdefault(self.mode,{}).setdefault(name,[]).append(
                    (self.fingerprint(inputs),self.fingerprint(outputs)))
        return record

    def compare(self):
        live=self.events.get('live',{});old=self.events.get('reference',{})
        return {name:dict(exact_values=set(live.get(name,[]))==set(old.get(name,[])),
                          live_calls=len(live.get(name,[])),reference_calls=len(old.get(name,[])))
                for name in set(live)|set(old)}


def model_receipt(model):
    output={}
    for group in ('first','second'):
        output[group]={}
        for name,part in getattr(model,group).items():
            h=hashlib.sha256()
            for key,value in part.state_dict().items():
                h.update(key.encode());h.update(value.detach().cpu().contiguous().numpy().tobytes())
            output[group][name]=dict(parameters=sum(p.numel() for p in part.parameters()),state_sha256=h.hexdigest())
    return output


def check_point(model,corpus,preview,name,q,seed):
    started=time.perf_counter()
    env=corpus.environment(name)
    observed=[]
    transitions=[]
    encode=env.encode
    transition=env.transition
    def tracked(points):
        observed.append(dict(n0=len(points),grid_sha256=digest(points)))
        return encode(points)
    env.encode=tracked
    def track_transition(action,root=False):
        before_points=env.points
        value=transition(action,root=root)
        if model.forward_audit.mode=='live':
            transitions.append((str(action['family']),root,Plan.difference(before_points,env.points)))
        return value
    env.transition=track_transition
    before=corpus.budget.used
    model.forward_audit.events={}
    try:
        # Runs the live inherited first Forward plus the independent old path.
        live=result_row(corpus,preview,model,name,q,seed,verify=True)
    finally:
        env.encode=encode
        env.transition=transition
    if not live['checked'] or not all(live['checked'].values()):
        atomic_json(corpus.root/'first_mismatch.json',dict(series=name,q=q,checked=live['checked']))
        raise RuntimeError('Update-zero mismatch: '+str(live['checked']))
    first_features=model.forward_audit.compare()
    if not all(x['exact_values'] for x in first_features.values()):
        atomic_json(corpus.root/'first_features_mismatch.json',dict(series=name,q=q,features=first_features))
        raise RuntimeError('First-stage leaf input/output mismatch')
    native=next(x for x in corpus.native_curve(name) if x['voxel_size']==q)
    original=grid(native,corpus.records[name])
    anchor=get_grid(live['anchor']);final=get_grid(live['row'])
    first=Plan([],[])
    if getattr(model,'uses_plan_emission',False):first=model.first_plan
    else:
        for _,_,part in transitions:first=first.then(part,original)
    reference_plan=Plan.difference(original,anchor)
    if not np.array_equal(first.remove,reference_plan.remove) or not np.array_equal(first.add,reference_plan.add):
        raise RuntimeError('First-stage emitted transition Plans do not compose to the live Forward')
    second=Plan.difference(anchor,final)
    tick=time.perf_counter();compiled=first.then(second,original)
    composition_seconds=time.perf_counter()-tick
    tick=time.perf_counter();output=compiled.apply(original)
    materialization_seconds=time.perf_counter()-tick
    if not np.array_equal(output,unique_rows(final)):
        raise RuntimeError('Single final Plan application differs')
    tick=time.perf_counter();hierarchy=Hierarchy(original,range(1,8))
    hierarchy_build_seconds=time.perf_counter()-tick
    tick=time.perf_counter();metadata={l:hierarchy.update(first,l) for l in range(1,8)}
    delta_seconds=time.perf_counter()-tick
    tick=time.perf_counter()
    exact={l:unique_rows(anchor//2**l,return_counts=True) for l in range(1,8)}
    full_seconds=time.perf_counter()-tick
    equal={str(l):all(np.array_equal(a,b) for a,b in zip(metadata[l],exact[l])) for l in range(1,8)}
    equal['0']=hierarchy.n0(first)==len(anchor)
    if not all(equal.values()):raise RuntimeError('Incremental hierarchy differs')
    # Compare every second-stage feature vector and scorer output with the
    # independent old state, not just the eventual winning stream.
    live_state=corpus.state_from(name,q,seed,live['root'],live['anchor'])
    old_state=State(name,corpus.records[name],q,corpus.base(name,q),live_state.gt,seed)
    left=candidates(corpus,preview,live_state,model.second['actor'])
    right=candidates(corpus,preview,old_state,model.second['actor'])
    feature_checks=[]
    for a,b in zip(left,right):
        feature_checks.append(dict(id=a['id']==b['id'],plan=a['plan']==b['plan'],
            structure=np.array_equal(a['x'],b['x']),
            geometry=np.array_equal(a['features']['geometry'],b['features']['geometry']),
            bits=a['features']['bits']==b['features']['bits'],
            scores=torch.equal(model.second['scorer'](a['features'],a['x']),model.second['scorer'](b['features'],b['x']))))
    if len(left)!=len(right) or not all(all(x.values()) for x in feature_checks):
        raise RuntimeError('Second-stage features or scores differ')
    projected_checks=[];projected_seconds=0.
    if q>=1.75:
        import copy
        from .projected import Space as ProjectedSpace
        root_plan=Plan.difference(original,get_grid(live['root']))
        with np.load(live['anchor']['actual']['native_context']) as ctx:
            tick=time.perf_counter()
            projected=ProjectedSpace(original,first,root_plan,(ctx['coords'],ctx['probability']),
                                     np.asarray(live_state.sig['origin']),q,live['anchor']['bits'],seed)
            projected_seconds=time.perf_counter()-tick
        old_space=old_state.actions()
        for level,families in old_space.by_level.items():
            for family,moves in families.items():
                changed=projected.by_level[level][family]
                if len(moves)!=len(changed):raise RuntimeError('Projected candidate pool count differs')
                for a,b in zip(moves,changed):
                    if a.coverage!=b.coverage or any(not np.array_equal(getattr(a,k),getattr(b,k)) for k in ('source','target','remove','add')):
                        raise RuntimeError('Projected candidate pool differs')
        state=copy.copy(live_state);state.space=projected
        proposed=candidates(corpus,preview,state,model.second['actor'])
        if len(proposed)!=len(left):raise RuntimeError('Projected shortlist count differs')
        for a,b in zip(left,proposed):
            checked=dict(id=a['id']==b['id'],plan=a['plan']==b['plan'],
                         structure=np.array_equal(a['x'],b['x']),
                         geometry=np.array_equal(a['features']['geometry'],b['features']['geometry']),
                         probability=a['probability']==b['probability'],
                         points=np.array_equal(a['points'],b['points']),
                         scores=torch.equal(model.second['scorer'](a['features'],a['x']),model.second['scorer'](b['features'],b['x'])))
            if not all(checked.values()):raise RuntimeError('Projected features/selection differ: '+str(checked))
            projected_checks.append(checked)
    # An actual final call uses the composed original-input Plan. Native cache
    # reuse is valid here because the integer Codec input is exactly equal.
    env.frame.base,env.ready,env.v=live_state.gt,True,q
    encoded=env.encode(output)
    final_equal=fingerprint(encoded)==fingerprint(live['row'])
    if not final_equal:raise RuntimeError('Composed Plan Codec/metric mismatch')
    result=dict(series=name,q=q,legacy=live,checked=live['checked'],
        final_plan=dict(remove=compiled.remove.tolist(),add=compiled.add.tolist()),
        first_plan=dict(remove=len(first.remove),add=len(first.add)),
        first_plan_transitions=[dict(family=f,root=is_root,remove=len(part.remove),add=len(part.add))
                                for f,is_root,part in transitions],
        first_plan_emitted=getattr(model,'uses_plan_emission',False),
        second_plan=dict(remove=len(second.remove),add=len(second.add)),
        hierarchy_equal=equal,features_equal=feature_checks,final_codec_equal=final_equal,
        first_network_features=first_features,
        projected_checks=projected_checks,projected_pool_seconds=projected_seconds,
        final_apply_calls=1,legacy_observation_calls=len(observed),
        legacy_distinct_observation_arrays=len({x['grid_sha256'] for x in observed}),
        legacy_intermediate_arrays_retained=True,
        production_ready=False,new_actual=corpus.budget.used-before,
        seconds=time.perf_counter()-started,composition_seconds=composition_seconds,
        final_apply_seconds=materialization_seconds,hierarchy_build_seconds=hierarchy_build_seconds,
        delta_hierarchy_seconds=delta_seconds,full_hierarchy_seconds=full_seconds,
        codec_cache_reused=corpus.budget.used==before)
    return result


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,required=True)
    p.add_argument('--series',nargs='+',default=['loot','david'])
    p.add_argument('--widths',type=float,nargs='+',default=[3.])
    p.add_argument('--budget',type=int,default=64)
    p.add_argument('--reuse-run',type=Path,action='append',default=[])
    p.add_argument('--plan-emission',action='store_true')
    a=p.parse_args(argv);r=a.run_root.resolve()
    r.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(247);np.random.seed(247)
    corpus_class=Corpus
    if a.plan_emission:
        from .planning_input import Corpus as PlanningCorpus
        corpus_class=PlanningCorpus
    corpus=corpus_class(r,a.budget,a.reuse_run);preview=AnchorPreview(r)
    corpus.verify_atomic_replay=True
    try:
        # Unique per-invocation observation scope forces the 42.pth Forward.
        corpus.load_observer();corpus.refresh_observer()
        corpus.observer_version+='_'+str(time.time_ns())
        model=Models(corpus,torch.load(ORIGINAL,map_location='cpu'),learn_observer=True)
        if a.plan_emission:
            from types import MethodType
            from .first_planner import first_forward
            model.first_forward=MethodType(first_forward,model)
            model.uses_plan_emission=True
        model.forward_audit=ForwardAudit(model)
        atomic_json(r/'models.json',dict(reference_checkpoint=str(ORIGINAL),sha256=sha256(ORIGINAL),modules=model_receipt(model)))
        torch.save(dict(schema='route12-reference-only-v1',model=model.state_dict()),r/'initial.pth')
        results=[];series={}
        for name in a.series:
            if name not in {**corpus.groups['train'],**corpus.groups['calibration']}:
                raise ValueError('Reference audit restricted to research training/calibration inputs')
            for q in a.widths:
                print('Route12 reference',name,q,flush=True)
                row=check_point(model,corpus,preview,name,q,247)
                atomic_json(r/f'{name}_{q}.json',row);results.append(row)
                print(name,q,'equal',all(row['checked'].values()),'Actual',row['new_actual'],flush=True)
            if set(a.widths)==set(corpus.records[name]['entry']['voxels']):
                base=corpus.native_curve(name)
                rows=[next(v['legacy']['row'] for v in results if v['series']==name and v['q']==q)
                      for q in corpus.records[name]['entry']['voxels']]
                series[name]=curves(base,rows)
        atomic_json(r/'summary.json',dict(points=len(results),equal_points=sum(all(v['checked'].values()) for v in results),
            BD=series,production_ready=False,
            reason='Exact reference still uses legacy intermediate point arrays and Native observations'))
    finally:preview.close();corpus.close()


if __name__=='__main__':main()
