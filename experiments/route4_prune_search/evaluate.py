"""One Validation-frozen policy on new test frames; no test-time Actual search."""
import json
from pathlib import Path
from experiments.route4_prune_search.runner import TEST,DENSE,cost
from experiments.route4_prune_search.positions import inputs,choose
from experiments.route4_frozen_rd.stages import curve_results
from utils.bdrate.io import save_json,sha256


def run(study):
    selected=json.loads((study.folder/'selection.json').read_text())
    if not selected['advance_to_test']:
        save_json(study.folder/'test_skipped.json',dict(reason=selected['reason'],no_test_measurements=True));return
    frozen=json.loads((study.folder/'frozen_sources.json').read_text())
    changed=[p for p,h in frozen.items()if sha256(p)!=h]
    if changed:raise RuntimeError('Source changed after Validation freeze: '+str(changed))
    save_json(study.folder/'test_started.json',dict(selection_sha256=sha256(study.folder/'selection.json'),
        settings_updates_permitted=False,test_frames=TEST,encoder_search=False))
    outcomes=[]
    for gt in TEST:
        base=[];full=[];prune=[];mine=[]
        for v in DENSE:
            b=study.measure(gt,v,baseline=True,label='test_baseline');base.append(b)
            full.append(study.measure(gt,v,checkpoint='42',label='test_route4'))
            prune.append(study.measure(gt,v,checkpoint='42',families=('Prune',),label='test_prune42'))
            data=inputs(study,gt,v,selected['checkpoint']);candidates,details=choose(data,selected['rule'])
            definition=study.folder/'test_plans'/f'{Path(gt).stem}_{v}.json';definition.parent.mkdir(exist_ok=True)
            save_json(definition,dict(gt=gt,voxel_size=v,checkpoint=selected['checkpoint'],rule=selected['rule'],candidates=candidates,details=details))
            mine.append(study.custom(gt,v,selected['checkpoint'],candidates,'test_selected',dict(plan_definition=str(definition),**details)))
        for name,rows in [('route4',full),('prune42',prune),('selected',mine)]:
            outcomes.append(dict(gt=gt,method=name,baseline=base,mine=rows,BD=curve_results(base,rows),
                matched_quality=[cost(r,base)for r in rows],checkpoint='42'if name!='selected'else selected['checkpoint']))
    save_json(study.folder/'test_outcomes.json',outcomes)
