"""Three-curve fixed-weight width diagnostics, not a learning-effect comparison."""
import json,torch
from pathlib import Path
from analyze import summarize
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
def equal(a,b,k):return a[k].keys()==b[k].keys() and all(torch.equal(v,b[k][name]) for name,v in a[k].items())
def initial_points(root):
    values={}
    for p in root.glob('initial_training_*.json'):
        v=json.loads(p.read_text())
        for row in v['points']:values[v['summary']['series'],row['q']]=row
    return values
def training_points(root):
    result={}
    for i in range(1,4):
        v=json.loads((root/f'curve_{i:06d}.json').read_text())
        for p in v['points']:result[i,p['q']]=p
    return result
def main():
    roots={'base':BASE/'report44_e45_none_cpu','hot135':BASE/'report44_width_hot135_none_cpu','sigma150':BASE/'report44_width_sigma150_none_cpu'}
    values={};checks={}
    ref=torch.load(roots['base']/'initial.pth',map_location='cpu')
    reference_points=initial_points(roots['base'])
    base_training=training_points(roots['base'])
    for name,root in roots.items():
        final=root/'curve_000003.pth'
        if not final.exists():continue
        initial=torch.load(root/'initial.pth',map_location='cpu');latest=torch.load(final,map_location='cpu')
        p=initial_points(root);fields=['prune_hash','final_plan_sha256','streams_sha256','decoded_sha256','bits','d1_psnr','d2_psnr','observer_candidate_order_sha256']
        checks[name]=dict(initial_greedy_points_equal=p.keys()==reference_points.keys() and len(p)==27 and all(x[field]==reference_points[key][field] for key,x in p.items() for field in fields),
            initial_model_equal=equal(ref,initial,'model'),initial_observer_equal=equal(ref,initial,'observer'),
            model_unchanged=equal(initial,latest,'model'),observer_unchanged=equal(initial,latest,'observer'),
            no_optimizer_state=all(not v['state'] for v in latest['optimizer'].values()),zero_updates=latest['optimizer_updates']==0)
        values[name]=summarize(root,limit=3)
        values[name]['actual_used_full_run_not_prefix']=values[name].pop('actual_used')
        counts={k:0 for k in ['sampled','prune_amount_ratio_changed','prune_set_changed','final_plan_changed','bits_changed']}
        for key,p in training_points(root).items():
            b=base_training[key]
            assert all(p[k]==b[k] for k in ['epsilon','observer_sampled','first_exploration_branch','proposal_exploration_branch'])
            if p['observer_sampled']:
                counts['sampled']+=1;counts['prune_amount_ratio_changed']+=int(p['observer_amount']['Prune']['ratio']!=b['observer_amount']['Prune']['ratio'])
            for label,field in [('prune_set_changed','prune_hash'),('final_plan_changed','final_plan_sha256'),('bits_changed','bits')]:counts[label]+=int(p[field]!=b[field])
        values[name]['paired_width_changes_vs_base']=counts
    result=dict(scope='Three curves = one frame pass, diversity/stability only; never infer learning superiority. Baseline common source is saved comparison revision; optional widths use independent source with default-scale equivalence tests. Actual consumption differs and is retained.',values=values,checks=checks,all_pass=all(all(x.values()) for x in checks.values()))
    (OUT/'width_comparison.json').write_text(json.dumps(result,indent=2));assert result['all_pass'];print({k:dict(curves=v['curves'],actual_first3=v['training_actual'],bins=v['sampled_amount_bins']) for k,v in values.items()})
if __name__=='__main__':main()
