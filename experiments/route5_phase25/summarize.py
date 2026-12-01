"""Read completed Phase2.5 artifacts into full-precision CSV/JSON; no experiments."""
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT));HERE=Path(__file__).resolve().parent


def csv_file(name,rows):
    with (HERE/name).open('x',newline='')as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    cases=[]
    for experiment in ('family_actual','same_menu_contrast64','expanded_context32'):
        for path in sorted((HERE/experiment).glob('frame*_*/measurement.json')):
            r=json.loads(path.read_text());ctx=r['context'];op=r['operations']
            cases.append(dict(experiment=experiment,case=r['name'],source=r['source'],GT_bits=r['GT_bits'],MINE_bits=r['MINE_bits'],
                rate_percent=r['rate_percent'],CD=r['CD'],objective=r['objective'],Add=op['Add'],Prune=op['Prune'],
                selected_events=op['selected_events'],voxel_charge=op['realized_charge'],
                delta_N0=r['after_counts'][0][0]-r['before_counts'][0][0],
                delta_N1=r['after_counts'][0][1]-r['before_counts'][0][1],delta_N2=r['after_counts'][0][2]-r['before_counts'][0][2],
                changed_labels=ctx['changed_labels'],unchanged_labels_changed_CDF=ctx['unchanged_labels_changed_CDF'],
                fixed_CDF_label_delta=ctx['fixed_CDF_label_delta'],recomputed_context_delta=ctx['recomputed_context_delta'],
                topology_NLL_delta=ctx['topology_delta'],total_NLL_delta=ctx['NLL_delta'],
                within_provisional_CD_ceiling=r['acceptable_CD'],negative_two_term_cost=r['improves_two_term_objective']))
    training=[];gradients=[];validation=[];rollups={};probes={}
    for experiment,modes in [('paired_training',('uniform','context-stratified')),('multiscale_training',('context-stratified',))]:
        for mode in modes:
            folder=HERE/experiment/mode;rows=[]
            for path in sorted(folder.glob('step_*/post_update.json')):
                r=json.loads(path.read_text());l=r['learning'];op=r['operations'];key=experiment+'/'+mode
                row=dict(branch=key,step=r['local_step'],source=r['frame'],rate_percent=r['rate_percent'],CD=r['CD'],
                    objective=l['objective'],budget=op['requested_budget'],voxel_charge=op['realized_charge'],
                    Add=op['Add'],Prune=op['Prune'],pre_clip_L2=l['gradient_pre_clip_L2'],clipped=l['clipped'],
                    rate_advantage=l['rate_advantage'],CD_advantage=l['CD_advantage'],
                    sampled_logp_change=r['sampled_log_probability_after_update']-r['log_probability'],
                    Adam_descent_alignment=r['update_descent_alignment'],seconds=r['seconds'])
                rows.append(row);training.append(row)
                for role,g in l['gradients'].items():
                    gradients.append(dict(branch=key,step=r['local_step'],module=role,
                        rate_L2=g['rate']['l2'],rate_RMS=g['rate']['rms'],CD_L2=g['CD']['l2'],CD_RMS=g['CD']['rms'],
                        before_clip_L2=g['before_clip']['l2'],after_clip_L2=g['after_clip']['l2'],
                        after_clip_RMS=g['after_clip']['rms'],update_L2=g['update_L2'],relative_update=g['relative_update'],
                        rate_CD_cosine=g['rate_CD_cosine']))
            rollups[key]=dict(steps=len(rows),mean_rate_percent=float(np.mean([x['rate_percent']for x in rows])),
                mean_CD=float(np.mean([x['CD']for x in rows])),negative_Actual_steps=sum(x['rate_percent']<0 for x in rows),
                clip_frequency=float(np.mean([x['clipped']for x in rows])))
            for tag in ('before','after'):
                r=json.loads((folder/('validation_'+tag)/'validation.json').read_text())
                validation.append(dict(branch=key,stage=tag,rate_percent=r['rate_percent'],CD=r['CD'],
                    Add=r['operations']['Add'],Prune=r['operations']['Prune'],quality=r['decoded_quality']))
            if mode!='uniform':
                probes[key]={tag:json.loads((folder/('oracle_probability_'+tag+'.json')).read_text())for tag in ('before','after')}
    csv_file('actual_cases.csv',cases);csv_file('training_steps.csv',training);csv_file('gradients.csv',gradients)
    # Count successful new encodes from actual result files, including cold GT,
    # independent of runner restart counters. Existing external caches excluded.
    actual_files=sorted(HERE.glob('**/codec/result.json'))
    if len(actual_files)>32:raise RuntimeError('Actual encode budget exceeded')
    ledger=[]
    for path in actual_files:
        r=json.loads(path.read_text());ledger.append(dict(result=str(path.relative_to(HERE)),bits=r['bits'],decoded=r.get('decoded',True)))
    csv_file('actual_ledger.csv',ledger)
    baseline=json.loads((HERE/'baseline.json').read_text());allowed={
        'models/utils/pointcloud/route5_actions.py','models/modules/route5_policy.py','models/utils/training/route5_training.py'}
    changed=[]
    for path,h in baseline['sha256'].items():
        p=Path(path)
        if hashlib.sha256(p.read_bytes()).hexdigest()!=h:
            relative=str(p.relative_to(ROOT));changed.append(relative)
            if relative not in allowed:raise RuntimeError('Protected file changed: '+path)
    legacy={}
    for route in (1,2,3,4):
        record=torch.load(HERE/('legacy_route%d.pt'%route),map_location='cpu')
        legacy[route]={k:v for k,v in record.items()if k.endswith('_equal')}
    quality=json.loads((HERE/'oracle_quality/completed.json').read_text())
    summary=dict(baseline_commit=baseline['head'],final_git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
        actual_new_encodes=len(ledger),additional_decode_only=2,total_optimizer_steps=len(training),cases=cases,
        training=training,rollups=rollups,gradients=gradients,validation=validation,probability_probes=probes,
        oracle_quality=quality,legacy_regression=legacy,protected_count=len(baseline['sha256']),intentional_changes=changed,
        original_budget_probe_correction='paired_training oracle probabilities used a hypothetical cap=32. Under its actual fractional cap=1551, K=32 had probability zero. Only multiscale_training probes use configured Amount support.',
        performance_qualified=False,BD_rate_measured=False,Phase3_recommended=False)
    with (HERE/'summary.json').open('x')as f:json.dump(summary,f,indent=2)
    print('New encodes:',len(ledger),'optimizer steps:',len(training));print(json.dumps(rollups,indent=2))


if __name__=='__main__':main()
