"""固定fine候補の改善/悪化をActual確認する。Teacher超えを仮定しない。"""
import json
from pathlib import Path
import numpy as np
from experiments.route8.data import registry,frame_for
from models.route8.features import candidate_set
from experiments.route7_distill.train import restore
from experiments.route8.data import R7
from experiments.route8.rd import score
from utils.bdrate.io import save_json,read_vertices

def check(root):
    root=Path(root);output=root/'improvement_audit.json'
    if output.exists():return json.loads(output.read_text())
    selector,_=restore(R7/'best_policy.pth');selected=[];counts={};records=[]
    from experiments.route8.train import restore as restore8
    from experiments.route8.evaluate import ranked
    proposer,_=restore8(root/'training/mixed_kl/candidate.pth')
    for r in registry(root):
        e=r['entry']
        if e['role'] not in ('train_cached','train_additional','train_mixed'):continue
        n=counts.get(e['dataset'],0)
        if n<2:selected.append(r);counts[e['dataset']]=n+1
    for record in selected:
        f=frame_for(record)
        try:
            f.prepare()
            for v in [record['entry']['voxels'][i] for i in (2,4,7)]:
                inp=f.inputs(v);coarse=candidate_set(inp,selector,'coarse');unified=candidate_set(inp,selector,'unified')
                labels=f.direct(v,unified);coarse_values=[score(f.base,r)[0] for r in labels[:len(coarse)]]
                best=min(s for s in coarse_values if s is not None)
                fine=[(score(f.base,r)[0],a,r) for a,r in zip(unified[len(coarse):],labels[len(coarse):])]
                fine=[r for r in fine if r[0] is not None]
                predicted=ranked(proposer,selector,inp,record['entry'],'unified')
                fine_keys={(a['n0'],a['n1']) for _,a,_ in fine}
                proposal=next((a for a in predicted if (a['n0'],a['n1']) in fine_keys),None)
                chosen=[] if proposal is None else [next(r for r in fine if(r[1]['n0'],r[1]['n1'])==(proposal['n0'],proposal['n1'])),max(fine,key=lambda r:r[0])]
                seen=set()
                for c,a,direct in chosen:
                    if(a['n0'],a['n1']) in seen:continue
                    seen.add((a['n0'],a['n1']));actual=f.actual(v,a)
                    if actual is None:
                        records.append(dict(cloud=record['entry']['id'],voxel=v,action=a,status='X0 infeasible'));continue
                    cost=score(f.base,actual)[0]
                    same=np.array_equal(np.unique(read_vertices(actual['actual']['decoded_path'])[0],axis=0),np.unique(read_vertices(direct['decoded_path'])[0],axis=0))
                    records.append(dict(cloud=record['entry']['id'],dataset=record['entry']['dataset'],voxel=v,action=a,
                        coarse_best_percent=best,direct_percent=c,Actual_percent=cost,Actual_bits=actual['bits'],
                        direct_equals_Actual_coordinates=same,beats_coarse_local=cost is not None and cost<best,
                        network_proposed=(a['n0'],a['n1'])==(proposal['n0'],proposal['n1']),
                        direct_reference_bits_equal_Actual=actual['bits']==direct['bits'],
                        trust='physical Actual, training diagnostic only'))
        finally:f.close()
    result=dict(records=records,new_network_added=False,training_only=True,
        purpose='格子外の良い候補と悪い候補を共通候補表現で回帰する。最終採否はActual固定Validation。')
    save_json(output,result);return result
