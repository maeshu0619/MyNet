"""Validate then hold out-test one fixed operation ablation, without retraining."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from experiments.route4_frozen_rd.runner import Study,VALIDATION,TEST,VOXELS
from experiments.route4_frozen_rd.stages import curve_results,records
from utils.bdrate.io import save_json,sha256


def curves(study,clouds):
    outcomes=[]
    for gt in clouds:
        baseline=[study.measure(gt,v,baseline=True,label='fixed_prune_baseline') for v in VOXELS]
        mine=[study.measure(gt,v,families=('Prune',),checkpoint='42',label='fixed_prune') for v in VOXELS]
        outcomes.append(dict(gt=gt,method='fixed_prune_only',baseline=baseline,mine=mine,
            fair=curve_results(baseline,mine),conventional=curve_results(baseline,mine),
            config=dict(phase=[0,0,0],checkpoint='42',strength=1.,families=['Prune'],voxels=VOXELS),
            role='Fixed Validation-selected family ablation; same original Network Prune Where/Amount, no new learning'))
    return outcomes


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    if (a.root/'test_selection_sha.json').exists():raise RuntimeError('Must register and validate before any held-out Test starts')
    source=sha256(__file__)
    save_json(a.root/'fixed_prune_validation_started.json',dict(registered_before_Test=True,source_sha256=source,
        criterion='Negative mean D1 AND D2 Validation BD-rate; no Test-based choice',
        profile=dict(checkpoint='42',phase=[0,0,0],families=['Prune'],strength=1.,voxels=VOXELS)))
    validation=Study(a.root,'fixed_prune_validation')
    try:
        outcomes=curves(validation,VALIDATION)
        averages={m:sum(x['fair'][m]['akima']['bd_rate_percent'] for x in outcomes)/len(outcomes)
            if all(x['fair'][m]['akima']['status']=='ok' for x in outcomes) else None for m in ('d1','d2')}
        adopt=all(v is not None and v<0 for v in averages.values())
        save_json(a.root/'fixed_prune_validation_outcomes.json',outcomes)
        save_json(a.root/'fixed_prune_validation_completed.json',dict(adopt_for_Test=adopt,mean_BD=averages,
            profile_source_sha256=source,completed_before_Test=not (a.root/'test_selection_sha.json').exists()))
        print('FIXED_PRUNE_VALIDATION',averages,'adopt',adopt,flush=True)
    except BaseException:
        if not (a.root/'fixed_prune_validation_completed.json').exists():
            save_json(a.root/'fixed_prune_validation_completed.json',dict(adopt_for_Test=False,error=True))
        raise
    finally:validation.close()
    if not adopt:return
    while not (a.root/'report_completed.json').exists():time.sleep(10)
    frozen=json.loads((a.root/'frozen_experiment_sources.json').read_text())
    if frozen.get(str(Path(__file__).resolve()))!=source:raise RuntimeError('Fixed family source was not frozen before Test')
    test=Study(a.root,'fixed_prune_test')
    try:
        result=curves(test,TEST)
        folder=a.root/'fixed_prune_control';folder.mkdir()
        save_json(folder/'outcomes.json',result)
        save_json(a.root/'fixed_prune_test_completed.json',dict(completed=True,settings_unchanged_since_Validation=True))
        print('FIXED_PRUNE_TEST_DONE',flush=True)
    finally:test.close()


if __name__=='__main__':main()
