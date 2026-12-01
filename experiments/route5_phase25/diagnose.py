"""Bounded Actual candidate-family diagnostics. No training or model changes.

Family-only uniform plans are diagnostic interventions, NOT learned inference.
All counts are charged in edited X0 voxels, including complete-parent bundles.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from models.modules.route5_policy import Route5VoxelEditor
from models.utils.pointcloud.route5_actions import build_menu,amount_choices,sample_legal_plan,execute_plan
from models.utils.pointcloud.hierarchical_occupancy import build_hierarchy,compare_hierarchies
from models.utils.training.route5_training import frame_observation
from models.utils.training.route5_learning import restore_checkpoint
from utils.bdrate.route5_actual import Route5ActualCodec,default_settings
from utils.bdrate.io import write_geometry,save_json

FAMILIES=('single_prune','X1_prune','X2_prune','axial_add')


def family_ids(menu):
    return np.array([3 if not len(r)else int(l)for r,l in zip(menu.removes,menu.levels)])


def trajectory_logp(bl,al,menu,action,amount_mode='fractional'):
    """Probability under full policy, even for a diagnostic intervention."""
    budget=action['requested_budget'];choices=amount_choices(menu.maximum_charge,amount_mode)
    out=bl.double().log_softmax(0)[choices.index(budget)];remaining=budget
    available=np.ones(len(menu.costs),dtype=bool)
    for chosen in action['selected']:
        indices=np.flatnonzero(available & (menu.costs<=remaining))
        if chosen not in indices:raise ValueError('Trajectory outside policy support')
        out=out+al[chosen].double()-torch.logsumexp(al[torch.tensor(indices)].double(),0)
        remaining-=int(menu.costs[chosen]);available[chosen]=False
        rows=menu.removes[chosen]
        if len(rows):
            for row in rows:
                available[menu.prune_incidence.get(int(row),[])]=False
                available[menu.add_incidence.get(int(row),[])]=False
        else:
            anchor=int(menu.anchors[chosen]);available[menu.prune_incidence.get(anchor,[])]=False
            available[menu.add_incidence.get(anchor,[])]=False
    return out


def context_arrays(path):
    result={};counter={}
    with np.load(path,allow_pickle=False)as z:
        for i,stage in enumerate(json.loads(str(z['sopa_stages']))):
            l=int(stage['level']);s=counter.get(l,0);counter[l]=s+1;prefix='sopa_stage_%03d_'%i
            xyz=z[prefix+'coords'].astype(np.int64)
            if (xyz<0).any()or(xyz>=2**20).any():raise ValueError('Context coordinate packing bounds')
            keys=(xyz[:,0]*2**40+xyz[:,1]*2**20+xyz[:,2])
            result[l,s]=(keys,z[prefix+'probability'].astype(np.float64),z[prefix+'occupied'].astype(bool))
    return result


def context_delta(before_path,after_path):
    before=context_arrays(before_path);after=context_arrays(after_path)
    fixed=context=unchanged=topology=0.;changed=affected=new=removed=0;total_before=total_after=0.
    def cost(p,y):return -np.log2(np.where(y,p,1.-p))
    for stage in before.keys()|after.keys():
        empty=(np.empty(0,dtype=np.int64),np.empty(0),np.empty(0,dtype=bool))
        k0,p0,y0=before.get(stage,empty);k1,p1,y1=after.get(stage,empty)
        _,a,b=np.intersect1d(k0,k1,assume_unique=True,return_indices=True)
        m0=np.ones(len(k0),dtype=bool);m0[a]=False;m1=np.ones(len(k1),dtype=bool);m1[b]=False
        c=cost(p1[b],y1[b])-cost(p0[a],y1[b]);same=y0[a]==y1[b]
        fixed+=float((cost(p0[a],y1[b])-cost(p0[a],y0[a])).sum());context+=float(c.sum())
        unchanged+=float(c[same].sum());changed+=int((~same).sum());affected+=int((same & (p0[a]!=p1[b])).sum())
        topology+=float(cost(p1[m1],y1[m1]).sum()-cost(p0[m0],y0[m0]).sum())
        total_before+=float(cost(p0,y0).sum());total_after+=float(cost(p1,y1).sum())
        new+=int(m1.sum());removed+=int(m0.sum())
    error=abs(total_after-total_before-fixed-context-topology)
    if error>1e-6:raise ValueError('NLL decomposition mismatch')
    return dict(before_NLL=total_before,after_NLL=total_after,NLL_delta=total_after-total_before,
        fixed_CDF_label_delta=fixed,recomputed_context_delta=context,unchanged_label_context_delta=unchanged,
        topology_delta=topology,changed_labels=changed,unchanged_labels_changed_CDF=affected,
        new_symbols=new,removed_symbols=removed,closure_error=error,scope='Integer-CDF NLL, not physical stream bits')


def plan_statistics(menu,action):
    ids=family_ids(menu);selected=np.array(action['selected'],dtype=np.int64)
    return {name:dict(menu_events=int((ids==f).sum()),menu_charge=int(menu.costs[ids==f].sum()),
        selected_events=int((ids[selected]==f).sum()),
        selected_voxel_charge=int(menu.costs[selected[ids[selected]==f]].sum()))for f,name in enumerate(FAMILIES)}


def evaluate(frame,menu,action,codec,folder,metadata,context=True):
    folder.mkdir();started=time.perf_counter()
    edited,operations=execute_plan(frame['coordinates'],menu,action)
    geometry=frame['reference'].measure(edited.numpy(),workers=2)
    write_geometry(folder/'MINE.ply',edited.numpy())
    actual=codec.encode(folder/'MINE.ply',folder/'codec',context=context,decode=False)
    after=build_hierarchy(edited,4,neighbors=False);delta=compare_hierarchies(frame['observation'].hierarchy,after)
    rate=100.*(actual['bits']/frame['actual']['bits']-1.)
    record=dict(metadata,source=frame['source'],GT_bits=frame['actual']['bits'],MINE_bits=actual['bits'],
        rate_percent=rate,CD=geometry['chamfer'],max_edit_distance=geometry['max_distance'],
        objective=3.*rate+150.*geometry['chamfer'],operations=operations,families=plan_statistics(menu,action),
        before_counts=frame['observation'].hierarchy.counts.tolist(),after_counts=after.counts.tolist(),
        hierarchy_delta=[dict(added=len(x['added']),removed=len(x['removed']),mask_changes=int(x['changed_child_mask'].sum()))for x in delta['levels']],
        Actual=actual,seconds=time.perf_counter()-started,diagnostic_oracle_only=True,
        acceptable_CD=geometry['chamfer']<=.001,improves_two_term_objective=rate<0 and 3.*rate+150.*geometry['chamfer']<0)
    if context:record['context']=context_delta(frame['actual']['native_context'],actual['native_context'])
    save_json(folder/'measurement.json',record)
    print(metadata['name'],'R',rate,'CD',record['CD'],'charge',operations['realized_charge'],flush=True)
    return record


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--input',type=Path,nargs='+',required=True);p.add_argument('--checkpoint',type=Path,required=True)
    p.add_argument('--budget',type=int,default=128);p.add_argument('--family-limit',type=int,default=512)
    p.add_argument('--seeds',type=int,nargs='+',default=[17]);args=p.parse_args()
    root=args.output.resolve();root.mkdir(parents=True,exist_ok=True);(root/'observations').mkdir(exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(42)
    model=Route5VoxelEditor().eval();restore_checkpoint(args.checkpoint,model)
    known={}
    # Reuse only verified fixed GT observations; never a cached learned feature/plan.
    for f in (ROOT/'experiments/route5_phase2/actual_smoke/observations').glob('*/frame.json'):
        d=json.loads(f.read_text());known[d['identity']]=str(f.parent)
    for f in (root/'observations').glob('*/frame.json'):
        d=json.loads(f.read_text());known[d['identity']]=str(f.parent)
    existing_actual=len(list(root.glob('frame*_*/codec/result.json')))+len(list((root/'observations').glob('*/codec/result.json')))
    codec=None;records=[]
    config=dict(arguments=vars(args),CD_ceiling=.001,scope='finite training-frame diagnostics; no performance qualification')
    if (root/'config.json').exists():
        if json.loads((root/'config.json').read_text())!=json.loads(json.dumps(config,default=str)):raise ValueError('Cannot resume with changed config')
    else:save_json(root/'config.json',config)
    try:
        worker=root/('worker_%03d'%len(list(root.glob('worker*'))))
        codec=Route5ActualCodec(worker,'/home/maejima/miniconda3/envs/sparsepcgc/bin/python',default_settings())
        for fi,source in enumerate(args.input):
            frame=frame_observation(source,model,codec,root/'observations',known)
            for seed in args.seeds:
                menu=replace(build_menu(frame['observation'].hierarchy,.006,args.family_limit,seed,frame['support']),maximum_charge=args.budget)
                ids=family_ids(menu)
                with torch.no_grad():
                    encoded=model.encoder(frame['coordinates'],observation=frame['observation'])
                    bl,al_fn=model.distribution(encoded,menu);al=al_fn(args.budget)
                    family_mass=torch.softmax(al.double(),0)
                    summary=dict(frame=str(source),seed=seed,menu_events=len(menu.costs),budget=args.budget,
                        budget_probabilities=torch.softmax(bl.double(),0).tolist(),
                        family_event_probability={name:float(family_mass[torch.tensor(ids==f)].sum())for f,name in enumerate(FAMILIES)},
                        family_expected_charge_mass={name:float((family_mass[torch.tensor(ids==f)]*torch.tensor(menu.costs[ids==f])).sum())for f,name in enumerate(FAMILIES)})
                    policy_file=root/('frame%d_seed%d_policy.json'%(fi,seed))
                    if not policy_file.exists():save_json(policy_file,summary)
                    for f,name in enumerate(FAMILIES):
                        case_name='frame%d_seed%d_%s'%(fi,seed,name)
                        measured=root/case_name/'measurement.json'
                        if measured.exists():records.append(json.loads(measured.read_text()));continue
                        forced_budget=torch.full_like(bl,-torch.inf);forced_budget[-1]=0
                        forced_family=torch.where(torch.tensor(ids==f),torch.zeros_like(al),torch.full_like(al,-torch.inf))
                        restricted=replace(menu,costs=np.where(ids==f,menu.costs,menu.maximum_charge+1))
                        action=None
                        for attempt in range(32):
                            trial=sample_legal_plan(forced_budget,forced_family,restricted,torch.Generator().manual_seed(seed+attempt))
                            # The support mask is independent of action quality, not Actual search.
                            if not trial['exhausted']:action=trial;break
                        if action is None:raise RuntimeError('Family cannot fill equal budget: '+name)
                        meta=dict(name=case_name,family=name,menu_seed=seed,
                            attempt=attempt,full_policy_log_probability=float(trajectory_logp(bl,al,menu,action)),
                            generating_distribution='uniform family-only intervention; not on-policy teacher')
                        records.append(evaluate(frame,menu,action,codec,root/meta['name'],meta))
                        save_json(root/('progress_%02d.json'%len(records)),dict(Actual_calls=existing_actual+codec.actual_calls,records=records))
                    # A direct sample of the original policy, conditioned ONLY on this common budget.
                    fb=torch.full_like(bl,-torch.inf);fb[-1]=0
                    action=sample_legal_plan(fb,al,menu,torch.Generator().manual_seed(seed+100))
                    meta=dict(name='frame%d_seed%d_policy_mix'%(fi,seed),family='policy_mix',menu_seed=seed,
                        full_policy_log_probability=float(trajectory_logp(bl,al,menu,action)),
                        generating_distribution='policy conditional on predeclared common budget; diagnostic only')
                    measured=root/meta['name']/'measurement.json'
                    records.append(json.loads(measured.read_text())if measured.exists()else evaluate(frame,menu,action,codec,root/meta['name'],meta))
                    save_json(root/('progress_%02d.json'%len(records)),dict(Actual_calls=existing_actual+codec.actual_calls,records=records))
            del frame,encoded
        save_json(root/'completed.json',dict(Actual_calls=existing_actual+codec.actual_calls,records=len(records),training_steps=0,performance_qualified=False))
    finally:
        if codec is not None:codec.close()


if __name__=='__main__':main()
