"""Validation-only bounded filters, regional ablations, and same-count swaps."""
import json
from pathlib import Path
import math
import numpy as np
from scipy.spatial import cKDTree
from experiments.route4_prune_search.runner import CHECKPOINT_LIST,VALIDATION,SIZES,DENSE,aggregate,cost
from experiments.route4_frozen_rd.common import grid
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import save_json as create_json,sha256,json_safe


def save_json(path,value):
    """Resume an identical immutable definition; never overwrite an artifact."""
    path=Path(path)
    if path.exists():
        if json.loads(path.read_text())!=json_safe(value):
            raise RuntimeError('Existing immutable definition differs: '+str(path))
        return
    create_json(path,value)


def geometry_risk(study,gt,v):
    """Exact singleton forward-NN MSE increase on unedited quantized GT.

    This is a proposal FILTER, never a substitute for decoded Actual RD.
    Joint removal can have interactions beyond this singleton diagnostic.
    """
    base,_=grid(study.xyz(gt),v,(0,0,0));physical=base*v
    d,indices=cKDTree(physical).query(study.xyz(gt),k=2,workers=2)
    values=np.bincount(indices[:,0],weights=np.maximum(d[:,1]**2-d[:,0]**2,0),minlength=len(base))/len(study.xyz(gt))
    return base,{tuple(p):float(x)for p,x in zip(base,values)}


def inputs(study,gt,v,cp):
    plan=study.plan(gt,v,checkpoint=cp)
    parent=Path(plan['file']).parent/'network'
    inventory=json.loads((parent/'candidate_inventory.json').read_text())
    arrays=np.load(parent/'candidate_scores.npz',allow_pickle=False)
    pool=[c for c in inventory['candidates']if c['operation']=='Prune']
    score_key=next((key for key in ('combined_logits_Prune','candidate_value_scores_Prune','network_scores_Prune')if key in arrays),None)
    score_vector=arrays[score_key].copy()if score_key is not None else None
    arrays.close()
    by_id={c['candidate_id']:c for c in pool}
    selected=[c for c in plan['candidates']if c['operation']=='Prune'];original_selected_count=len(selected)
    if not selected:raise ValueError('Frozen policy has no Prune candidates; do not manufacture a result')
    if not pool:raise ValueError('Original candidate pool was not observed; no invented replacement pool')
    base,risk=geometry_risk(study,gt,v)
    existing={tuple(p)for p in base}
    def coord(c):
        remove=c['remove_coords']
        if len(remove)!=1 or c['add_coords']:return None
        return tuple(map(int,remove[0]))
    selected=[c for c in selected if coord(c) in existing]
    if len({coord(c)for c in selected})!=len(selected):raise ValueError('Nonunique selected Prune coordinates')
    pool=[c for c in pool if coord(c) in existing]
    def score(c):
        entry=by_id.get(c['candidate_id'])
        if score_key is None or entry is None:return float('nan')
        return float(score_vector[entry['pool_index']])
    raw=[score(c)for c in selected]
    score_valid=bool(all(math.isfinite(x)for x in raw) and np.std(raw)>1e-12)
    median=(base.min(0)+base.max(0))/2
    def region(c):
        p=coord(c);return int(p[0]>=median[0])+2*int(p[2]>=median[2])
    def risk_of(c):return risk.get(coord(c),float('inf'))
    return dict(plan=plan,pool=pool,selected=selected,original_selected_count=original_selected_count,coord=coord,score=score,score_valid=score_valid,score_key=score_key,
                risk=risk_of,region=region,risk_map=risk,base=base)


def choose(data,name):
    selected=data['selected'];n=len(selected);details=dict(source_count=n,original_selected_count=data.get('original_selected_count',n),rule=name,score_array=data['score_key'],
        score_is_informative=data['score_valid'],geometry_filter='singleton GT-to-grid nearest-neighbour MSE increase; NOT decoded quality')
    if name=='full':return selected,details
    if name.startswith('score_drop'):
        fraction=int(name[-2:])/100
        if data['score_valid']:
            order=sorted(range(n),key=lambda i:(-data['score'](selected[i]),i))
            details['priority_source']='Observed frozen controller score array'
        else:
            order=list(range(n));details['priority_source']='Executed Network order fallback; scalar scores absent/constant, NOT a measured Critic ranking'
        keep=set(order[:int(math.floor(n*(1-fraction)))])
        return [c for i,c in enumerate(selected)if i in keep],details
    if name=='geometry_drop25':
        order=sorted(range(n),key=lambda i:(data['risk'](selected[i]),i));keep=set(order[:int(math.floor(n*.75))])
        return [c for i,c in enumerate(selected)if i in keep],details
    if name.startswith('region_drop'):
        region=int(name[-1]);details['excluded_region']=region
        return [c for c in selected if data['region'](c)!=region],details
    if name.startswith('parent'):
        stride=int(name[6]);released=int(math.floor(n*.25))
        worst=set(sorted(range(n),key=lambda i:(-data['risk'](selected[i]),i))[:released])
        retained=[c for i,c in enumerate(selected)if i not in worst]
        legal={data['coord'](c):c for c in data['pool']}
        legal.update({data['coord'](c):c for c in selected})
        parents,counts=np.unique(np.floor_divide(data['base'],stride),axis=0,return_counts=True)
        occupancy={tuple(p):int(k)for p,k in zip(parents,counts)}
        groups={}
        for point,c in legal.items():groups.setdefault(tuple(x//stride for x in point),[]).append(c)
        current={data['coord'](c)for c in retained}
        complete=[]
        for parent,candidates in groups.items():
            if len(candidates)!=occupancy[parent]:continue
            missing=[c for c in candidates if data['coord'](c)not in current]
            if missing:complete.append((float(np.mean([data['risk'](c)for c in missing])),len(missing),parent,missing))
        complete.sort(key=lambda x:x[:3])
        added=[]
        for _,_,_,missing in complete:
            if len(missing)>n-len(retained)-len(added):continue
            added.extend(missing);current.update(data['coord'](c)for c in missing)
        fill=sorted(legal.values(),key=lambda c:(data['risk'](c),-data['score'](c)if data['score_valid']else c.get('pool_index',0)))
        for c in fill:
            if len(retained)+len(added)>=n:break
            if data['coord'](c)not in current:added.append(c);current.add(data['coord'](c))
        result=retained+added
        assert len(result)==n and len(current)==n
        old={data['coord'](c)for c in selected}
        details.update(parent_stride=stride,released_budget=released,replaced_count=len(current-old),same_prune_count=True,
            proposal_only='Spatial parent completion from existing legal Network pool; parent reduction is NOT assumed to equal rate improvement')
        return result,details
    if name.startswith('replace'):
        fraction=int(name[-2:])/100
        selected_coords={data['coord'](c)for c in selected}
        available={}
        for c in data['pool']:
            key=data['coord'](c)
            if key not in selected_coords:available.setdefault(key,c)
        alternatives=sorted(available.values(),key=lambda c:(data['risk'](c),-data['score'](c) if data['score_valid'] else c['pool_index']))
        amount=min(int(math.floor(n*fraction)),len(alternatives))
        worst=sorted(range(n),key=lambda i:(-data['risk'](selected[i]),i))[:amount]
        remove=set(worst)
        result=[c for i,c in enumerate(selected)if i not in remove]+alternatives[:amount]
        assert len(result)==n and len({data['coord'](c)for c in result})==n
        details.update(replaced_count=amount,same_prune_count=True,unselected_legal_pool=len(available))
        return result,details
    raise ValueError(name)


def run(study):
    screen=json.loads((study.folder/'checkpoint_screen.json').read_text());anchors=screen['anchors']
    ranked=sorted(CHECKPOINT_LIST,key=lambda cp:screen['checkpoints'][cp]['score']['objective'])
    shortlist=ranked[:2]
    names=['full','score_drop25','score_drop50','geometry_drop25']+['region_drop'+str(i)for i in range(4)]+['replace10','replace25','parent2_replace25','parent4_replace25']
    save_json(study.folder/'position_search_definition.json',dict(checkpoint_shortlist=shortlist,rules=names,defined_before_position_Actual=True,
        test_not_started=True,no_test_data_in_selection=True,region_definition='Four fixed x/z bbox-midpoint quadrants',
        replacement='Remove largest singleton geometry-risk selected candidates; choose unselected legal Network pool candidates by increasing risk, score breaks ties; same Prune count',
        objective='mean D1/D2 log10 equal-quality rate plus half worse-metric log-rate'))
    all_cases=[];grouped={}
    for cp in shortlist:
        for gt in VALIDATION:
            for v in SIZES:
                data=inputs(study,gt,v,cp)
                for name in names:
                    candidates,details=choose(data,name)
                    definition=study.folder/'plan_definitions'/f'{Path(gt).stem}_{v}_{cp}_{name}.json'
                    definition.parent.mkdir(exist_ok=True)
                    save_json(definition,dict(gt=gt,voxel_size=v,checkpoint=cp,rule=name,details=details,candidates=candidates,
                        source_plan=data['plan']['file'],Prune_count=len(candidates)))
                    r=study.custom(gt,v,cp,candidates,'position_'+name,dict(plan_definition=str(definition),**details))
                    r=dict(r,method=name,matched_quality=cost(r,anchors[gt]),plan_definition=str(definition))
                    all_cases.append(r);grouped.setdefault((cp,name),[]).append(r)
                    with (study.folder/'position_actual.jsonl').open('a')as f:f.write(json.dumps(r)+'\n')
    ranking=[dict(checkpoint=cp,rule=name,score=aggregate(rows,anchors),rows=rows)for (cp,name),rows in grouped.items()]
    ranking.sort(key=lambda r:r['score']['objective'])
    save_json(study.folder/'position_ranking.json',ranking)
    reference=screen['checkpoints']['42']['score']
    passing=[r for r in ranking if all(r['score'][m]<reference[m]-.0002 for m in ('d1','d2'))]
    if not passing:
        save_json(study.folder/'selection.json',dict(advance_to_test=False,reason='No rule improves BOTH mean matched-quality metrics enough on 3 Validation sizes',
            reference=reference,best=ranking[0],no_full_9point_test=True));return
    best=passing[0];cp=best['checkpoint'];name=best['rule']
    validation=[]
    for gt in VALIDATION:
        base=anchors[gt];mine=[];reference_curve=[]
        for v in DENSE:
            data=inputs(study,gt,v,cp);candidates,details=choose(data,name)
            mine.append(study.custom(gt,v,cp,candidates,'full_validation_selected',details))
            reference_curve.append(study.measure(gt,v,checkpoint='42',families=('Prune',),label='full_validation_reference42'))
        validation.append(dict(gt=gt,baseline=base,mine=mine,reference=reference_curve,
            selected_BD=curve_results(base,mine),reference_BD=curve_results(base,reference_curve)))
    def mean(field,metric):
        rows=[r[field][metric]['akima']for r in validation]
        return float(np.mean([r['bd_rate_percent']for r in rows]))if all(r['status']=='ok'for r in rows)else None
    means={field:{m:mean(field,m)for m in ('d1','d2')}for field in ('selected_BD','reference_BD')}
    valid=all(means['selected_BD'][m] is not None and means['reference_BD'][m] is not None and means['selected_BD'][m]<means['reference_BD'][m]for m in ('d1','d2'))
    selected=dict(advance_to_test=valid,checkpoint=cp,rule=name,validation=validation,means=means,
        reason='Both full 9-point Validation metrics improve'if valid else 'Full Validation does not improve both metrics; stop before Test',
        settings_frozen_before_test=True,encoder_test_search=False)
    save_json(study.folder/'selection.json',selected)
    sources={str(p):sha256(p)for p in Path(__file__).parent.glob('*.py')}
    save_json(study.folder/'frozen_sources.json',sources)
    print('POSITION_SELECTION',cp,name,means,'advance',valid,flush=True)
