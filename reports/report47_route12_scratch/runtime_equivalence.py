"""Compare saved CPU runtime experiments without recomputing a Codec result."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
import torch


def equal(a, b):
    if isinstance(a, torch.Tensor):
        if not isinstance(b, torch.Tensor) or a.dtype != b.dtype or a.shape != b.shape:
            return False
        return bool(torch.all((a == b) | (torch.isnan(a) & torch.isnan(b)))) if a.is_floating_point() else torch.equal(a,b)
    if isinstance(a, np.ndarray):
        return isinstance(b,np.ndarray) and a.dtype==b.dtype and np.array_equal(a,b,equal_nan=True)
    if isinstance(a,dict):
        return isinstance(b,dict) and a.keys()==b.keys() and all(equal(v,b[k]) for k,v in a.items())
    if isinstance(a,(tuple,list)):
        return type(a)==type(b) and len(a)==len(b) and all(equal(x,y) for x,y in zip(a,b))
    return a==b


def compare_points(a,b):
    keys=('q','observer_candidate_order_sha256','prune_hash','first_plan_hash',
          'final_plan_sha256','streams_sha256','decoded_sha256','bits','d1_psnr','d2_psnr',
          'observer_amount','observer_log_probability','proposal_log_probability',
          'first_log_probability','first_action','family','second_selected')
    if len(a)!=len(b):raise ValueError('Point count mismatch')
    return [dict(q=x['q'],checks={k:equal(x[k],y[k]) for k in keys}) for x,y in zip(a,b)]


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference',required=True,type=Path)
    p.add_argument('--candidate',required=True,type=Path)
    p.add_argument('--output',required=True,type=Path)
    a=p.parse_args();result=dict(reference=str(a.reference),candidate=str(a.candidate),inputs={})
    def read(folder,name):
        path=next(folder.glob(name));result['inputs'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
        return json.loads(path.read_text())
    x=read(a.reference,'initial_training_*.json');y=read(a.candidate,'initial_training_*.json')
    result['initial_points']=compare_points(x['points'],y['points'])
    result['initial_bd']={k:equal(x['summary'][k],y['summary'][k]) for k in ('d1','d2','j_bd','pchip','valid')}
    if (a.candidate/'curve_000001.pth').exists():
        x=read(a.reference,'curve_000001.json');y=read(a.candidate,'curve_000001.json')
        result['sampled_points']=compare_points(x['points'],y['points'])
        keys=('d1','d2','j_bd','pg_loss','aux_loss','optimization_loss','primary_pg_audit',
              'gradient_audit','post_clip_audit','updates','relative_updates','learning_rates')
        result['learning']={k:equal(x['summary'][k],y['summary'][k]) for k in keys}
        states=[]
        for folder in (a.reference,a.candidate):
            path=folder/'curve_000001.pth';result['inputs'][str(path)]=hashlib.sha256(path.read_bytes()).hexdigest()
            states.append(torch.load(str(path),map_location='cpu'))
        result['updated_state']={k:equal(states[0][k],states[1][k]) for k in
            ('model','observer','optimizer','rng','torch_rng','numpy_rng','python_rng','observer_rng')}
        result['timing']={label:{k:row['summary'][k] for k in ('seconds','update_seconds','new_actual','main_peak_rss_mib')}
                          for label,row in [('reference',x),('candidate',y)]}
    groups=[result['initial_bd']]
    groups += [v['checks'] for v in result['initial_points']]
    groups += [v['checks'] for v in result.get('sampled_points',[])]
    groups += [result[k] for k in ('learning','updated_state') if k in result]
    result['all_exact']=all(all(g.values()) for g in groups)
    result['scope']='Same seed and policy, paired saved measurements. Runtime contracts remain distinct. '
    result['scope']+='Matching optimizer moments and updated tensors does not prove long-run convergence or equal wall time.'
    with a.output.open('x') as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items() if k not in ('initial_points','sampled_points','inputs')},indent=2))
    return 0 if result['all_exact'] else 1


if __name__=='__main__':raise SystemExit(main())
