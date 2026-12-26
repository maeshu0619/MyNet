"""Report measured candidate limits; oracle curves are diagnostic only."""
import argparse
from itertools import product
import json
from pathlib import Path
import numpy as np
from experiments.route8.rd import curves
from experiments.route9.run import atomic_json
from .data import SOURCE


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,required=True)
    a=p.parse_args(argv);r=a.root
    edits=[]
    for name in ('ablation','wide'):
        f=r/name/'candidates.json'
        if f.exists():edits+=json.loads(f.read_text())
    count_path=r/'count/count.json'
    counts=json.loads(count_path.read_text()) if count_path.exists() else []
    result={'candidates':{},'oracle':{},'network':{},'timing':{}}
    for folder in ('A1','A2_initial','A2_fine','A2_trained'):
        f=r/(folder+'_results')/'summary.json'
        if f.exists():
            result['network'][folder]={n:v['methods']['network'] for n,v in json.loads(f.read_text())['by_series'].items()}
    for name in ('loot','david'):
        base=[json.loads((SOURCE/'baselines'/name/str(q)/'baseline.json').read_text())['native']
              for q in (1.,1.25,1.5,1.75,2.,2.25,2.5,3.,4.)]
        for q in (1.75,3.):
            candidates={x['id']:x for x in edits if x['series']==name and x['q']==q and x['axes'] is not None}
            items=list(candidates.values())
            best=min(items,key=lambda x:max(x['axes']))
            positive=[x for x in items if max(x['axes'])<0]
            pick=max(items,key=lambda x:min(x['prediction']))
            chosen=pick if min(pick['prediction'])>0 else None
            loss=max(chosen['axes']) if chosen else 0.
            result['candidates'][f'{name}/{q}']=dict(unique=len(items),simultaneous=len(positive),
                best_axes=best['axes'],best_plan=best['plan'],
                scorer_choice=chosen['id'] if chosen else 'Keep',
                scorer_axes=chosen['axes'] if chosen else [0.,0.],
                regret=loss-min(0.,max(best['axes'])),
                requested_realized=[[x['requested_amount'],x['plan']['amount'],x['plan']['level']]
                                    for x in items])
        for label,records in (('A',edits),('A_plus_Count',edits+[x for x in counts if 'row' in x])):
            pools=[]
            for q in (1.75,3.):
                native=next(v for v in base if v['voxel_size']==q)
                candidates=[native]+[x['row'] for x in records if x['series']==name and x['q']==q]
                # Native-equivalent records count once, but different Count side streams remain distinct.
                candidates={ (v['bits'],v['d1_psnr'],v['d2_psnr'],v['n0'],v['n1']):v for v in candidates}
                pools.append(list(candidates.values()))
            best=None;examined=0;invalid=0
            for pair in product(*pools):
                mine=[next((v for v in pair if v['voxel_size']==b['voxel_size']),b) for b in base]
                metric=curves(base,mine);examined+=1
                strict=all(metric[m]['akima']['status']=='ok' and metric[m]['akima'].get('strict_status','ok')=='ok' for m in ('d1','d2'))
                if not strict:invalid+=1;continue
                objective=max(metric[m]['akima']['bd_rate_percent'] for m in ('d1','d2'))
                if best is None or objective<best['objective']:
                    best=dict(objective=objective,BD=metric,rows=list(pair))
            result['oracle'][f'{name}/{label}']=dict(examined=examined,invalid=invalid,best=best,
                scope='Exact enumeration at 1.75 and 3.0 only; other seven points unedited; not Network performance or a bound on unseen edits')
    for label,items in (('A',edits),('Count',counts)):
        x=[v.get('actual_seconds',v.get('seconds')) for v in items if v.get('new_actual')]
        if x:result['timing'][label]=dict(new_actual=len(x),mean=float(np.mean(x)),median=float(np.median(x)),p95=float(np.percentile(x,95)))
    atomic_json(r/'diagnostic_summary.json',result)
    print(json.dumps({k:{'unique':v['unique'],'good':v['simultaneous'],'best':v['best_axes'],'regret':v['regret']} for k,v in result['candidates'].items()},indent=2))
    for k,v in result['oracle'].items():print(k,[(m,v['best']['BD'][m]['akima']['bd_rate_percent']) for m in ('d1','d2')])


if __name__=='__main__':main()
