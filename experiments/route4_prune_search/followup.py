"""If first full Validation fails, check at most two already promising rules.

Only allowed when primary Test was skipped. All artifacts go to a NEW study;
the failed primary selection/results remain immutable. No test-based tuning.
"""
import argparse
import json
import math
from pathlib import Path
import shutil
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import numpy as np
from experiments.route4_prune_search.runner import PruneStudy,setup,DENSE,VALIDATION,CHECKPOINTS,digest
from experiments.route4_prune_search.positions import inputs,choose
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import save_json,sha256


class FollowupStudy(PruneStudy):
    def __init__(self,folder,stage,parent):
        super().__init__(folder,stage);self.parent=parent
        for p in (parent/'measurements').glob('*/measurement.json'):
            r=json.loads(p.read_text());self.actual_cache[(r['gt'],r['grid_hash'],r['voxel_size'],tuple(r['phase']))]=r['codec']
    def plan(self,gt,voxel,phase=(0,0,0),checkpoint='42'):
        if self.override is not None:return self.override
        key=digest(dict(gt=sha256(gt),voxel=voxel,phase=phase,checkpoint=sha256(CHECKPOINTS/(checkpoint+'.pth'))))
        for p in sorted((self.parent/'inference').glob(key+'*/plan.json')):
            return json.loads(p.read_text())
        return super().plan(gt,voxel,phase,checkpoint)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--parent',type=Path,required=True);a=p.parse_args()
    while not (a.parent/'report_completed.json').exists():time.sleep(10)
    primary=json.loads((a.parent/'selection.json').read_text())
    if primary['advance_to_test']:
        save_json(a.parent.parent/'followup_not_needed.json',dict(reason='Primary Validation passed; do not retune after Test'))
        return
    if (a.parent/'test_started.json').exists():raise RuntimeError('Test was already accessed; follow-up prohibited')
    ranking=json.loads((a.parent/'position_ranking.json').read_text())
    screen=json.loads((a.parent/'checkpoint_screen.json').read_text());reference=screen['checkpoints']['42']['score']
    previous=(primary.get('checkpoint'),primary.get('rule'))
    candidates=[r for r in ranking if (r['checkpoint'],r['rule'])!=previous and
        all(r['score'][m]<reference[m]-.0002 for m in ('d1','d2'))][:2]
    folder=a.parent.parent/'validation_followup';setup(folder)
    save_json(folder/'followup_protocol.json',dict(parent=str(a.parent),parent_Test_skipped=True,
        bounded_candidates=[dict(checkpoint=r['checkpoint'],rule=r['rule'])for r in candidates],
        criterion='Improve BOTH full 9-point Validation D1/D2 BD vs42 Prune100; choose lowest mean log-rate objective',
        role='Validation-only refinement; no independent test result observed'))
    for name in ('checkpoint_screen.json','position_ranking.json','position_actual.jsonl','capture_regression.json','data_guard.json'):
        if (a.parent/name).exists():shutil.copyfile(a.parent/name,folder/name)
    study=FollowupStudy(folder,'followup_validation',a.parent)
    selected=[]
    try:
        for option in candidates:
            values=[]
            for gt in VALIDATION:
                base=screen['anchors'][gt];mine=[];ref=[]
                for v in DENSE:
                    data=inputs(study,gt,v,option['checkpoint']);edits,details=choose(data,option['rule'])
                    mine.append(study.custom(gt,v,option['checkpoint'],edits,'followup_'+option['rule'],details))
                    ref.append(study.measure(gt,v,checkpoint='42',families=('Prune',),label='followup_reference'))
                values.append(dict(gt=gt,baseline=base,mine=mine,reference=ref,
                    selected_BD=curve_results(base,mine),reference_BD=curve_results(base,ref)))
            def average(field,m):
                rows=[r[field][m]['akima']for r in values]
                return float(np.mean([r['bd_rate_percent']for r in rows]))if all(r['status']=='ok'for r in rows)else None
            means={f:{m:average(f,m)for m in ('d1','d2')}for f in ('selected_BD','reference_BD')}
            valid=all(means['selected_BD'][m]is not None and means['selected_BD'][m]<means['reference_BD'][m]for m in ('d1','d2'))
            result=dict(advance_to_test=valid,checkpoint=option['checkpoint'],rule=option['rule'],validation=values,means=means,
                reason='Both full Validation metrics improved'if valid else 'Full Validation failed to improve both metrics',
                settings_frozen_before_test=True,encoder_test_search=False)
            selected.append(result);save_json(folder/('validation_'+option['rule']+'.json'),result)
            print('FOLLOWUP_VALIDATION',option['rule'],means,'advance',valid,flush=True)
        passing=[r for r in selected if r['advance_to_test']]
        if passing:
            best=min(passing,key=lambda r:sum(math.log10(1+r['means']['selected_BD'][m]/100)for m in ('d1','d2')))
        else:best=selected[0]if selected else dict(advance_to_test=False,reason='No other candidate passed 3-point screen')
        save_json(folder/'selection.json',best)
        save_json(folder/'frozen_sources.json',{str(p):sha256(p)for p in Path(__file__).parent.glob('*.py')})
        from experiments.route4_prune_search.evaluate import run as evaluate
        evaluate(study)
        from experiments.route4_prune_search.report import run as report
        report(study)
        save_json(folder/'all_completed.json',dict(completed=True))
    finally:study.close()


if __name__=='__main__':main()
