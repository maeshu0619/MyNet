"""Summarize completed physical measurements only. No model/experiment writes."""
import json, collections, statistics
from pathlib import Path

OUT = Path(__file__).resolve().parent
BASE = Path('/data/maejima/log/independent_experiments')
names = dict(initial='report43_cpu_development_initial',
             rb8='report43_cpu_development_full8',
             curve8='report43_cpu_development_control8')
evaluations = {}
for label, name in names.items():
    path = BASE/name/'evaluation.json'
    if path.exists():
        value = json.loads(path.read_text())
        evaluations[label] = dict(root=str(path.parent), **{
            key: value[key] for key in ('d1', 'd2', 'j_bd', 'valid')})
        evaluations[label]['frames'] = [{key: v.get(key) for key in
            ('series', 'd1', 'd2', 'j_bd', 'pchip', 'valid', 'seconds', 'new_actual')}
            for v in value['series']]
if 'initial' in evaluations:
    initial = evaluations['initial']
    for label in ('rb8', 'curve8'):
        if label not in evaluations:
            continue
        v = evaluations[label]
        v['delta_pp'] = {k: v[k]-initial[k] for k in ('d1', 'd2', 'j_bd')}
        v['both_nondegrading'] = all(v[k] <= initial[k]+1e-8 for k in ('d1', 'd2'))
        v['admissible_improvement'] = v['both_nondegrading'] and v['j_bd'] < initial['j_bd']-1e-8
        v['physical_changes'] = []
        for oldfile in sorted((BASE/names['initial']).glob('evaluation_*.json')):
            newfile = BASE/names[label]/oldfile.name
            if not newfile.exists():
                continue
            old = json.loads(oldfile.read_text()); new = json.loads(newfile.read_text())
            changes = []
            for a,b in zip(old['points'],new['points']):
                assert a['q'] == b['q']
                changes.append(dict(q=a['q'],
                    prune_changed=a['prune_hash']!=b['prune_hash'],
                    plan_changed=a['final_plan_sha256']!=b['final_plan_sha256'],
                    stream_changed=a['streams_sha256']!=b['streams_sha256'],
                    decoded_changed=a['decoded_sha256']!=b['decoded_sha256'],
                    bits_delta=b['bits']-a['bits'],
                    d1_psnr_delta=b['d1_psnr']-a['d1_psnr'],
                    d2_psnr_delta=b['d2_psnr']-a['d2_psnr'],
                    n0_delta=b['n0']-a['n0'],n1_delta=b['n1']-a['n1']))
            v['physical_changes'].append(dict(series=new['summary']['series'],points=changes))
(OUT/'development_comparison.json').write_text(json.dumps(evaluations,indent=2))

diagnostics = {}
for label, name in [('rb','report43_cpu_full_v4'),('curve','report43_cpu_curve_control')]:
    residuals = []; regrets = []; frequencies = collections.Counter(); byq = {}
    for path in sorted((BASE/name).glob('curve_*.json')):
        value=json.loads(path.read_text())
        for point, teacher in zip(value['points'],value['summary']['bd_teachers']):
            if 'keep_bd' not in teacher:
                frequencies['invalid_counterfactual_keep']+=1
                continue
            candidates=[c for c in teacher['candidates'] if 'true_gains' in c]
            costs={'Keep':teacher['keep_bd']['j_bd']}
            for c in candidates:
                costs[c['id']]=c['j_bd']
                residuals.extend([p-t for p,t in zip(c['predicted_gains'],c['true_gains'])])
                frequencies['candidates']+=1
                frequencies['candidate_both_positive']+=int(c['both_improve'])
                predicted=min(c['predicted_gains'])>0
                frequencies['candidate_false_rejection']+=int(c['both_improve'] and not predicted)
                frequencies['candidate_false_acceptance']+=int(not c['both_improve'] and predicted)
            if point['chosen'] in costs:
                regret=costs[point['chosen']]-min(costs.values())
                regrets.append(regret)
                byq.setdefault(str(point['q']),[]).append(regret)
            frequencies['selected_'+point['family']]+=1
    diagnostics[label]=dict(counts=frequencies,
        prediction_rmse_bd_pp=(statistics.mean(v*v for v in residuals)**.5 if residuals else None),
        mean_counterfactual_selection_regret_pp=statistics.mean(regrets) if regrets else None,
        max_counterfactual_selection_regret_pp=max(regrets,default=None),
        mean_regret_by_q={q:statistics.mean(v) for q,v in byq.items()},
        scope='Training exploratory candidates only; measured nine-point counterfactuals, not final greedy generalization')
(OUT/'candidate_diagnostics.json').write_text(json.dumps(diagnostics,indent=2))
print({k:{t:v[t] for t in ('d1','d2','j_bd')} for k,v in evaluations.items()})
print(diagnostics)
