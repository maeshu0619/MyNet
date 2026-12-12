"""保存モデルの再読込と、全保存streamの物理bitsを監査する。新規Codecは禁止。"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from utils.bdrate.io import sha256,json_safe
from experiments.route9.run import atomic_json
from experiments.route9.fast_environment import FastEnvironment,digest
from .policy import SplitPolicy
from .rollout import rollout


def audit(root):
    released=json.loads((root/'report/released_model.json').read_text())
    cp=Path(released['checkpoint'])
    if sha256(cp)!=released['sha256']:raise ValueError('release hash不一致')
    p=torch.load(cp,map_location='cpu');config=p['refine_config']
    model=SplitPolicy(None,config['freeze_root'],config.get('candidate_mode')=='coverage')
    model.load_state_dict(p['model']);model.eval();torch.set_num_threads(2)
    original=Path(p['release_provenance']['source']);trial=original.parents[2]
    protocol=json.loads((trial/'protocol.json').read_text());out=root/'report'/'replay'/cp.parent.name
    out.mkdir(parents=True,exist_ok=True);checks=[]
    for record in protocol['validation'][:2]:
        folder=trial/'validation'/original.parent.name/record['entry']['id']
        case=json.loads((folder/'completed.json').read_text());v=2.
        saved=next(x for x in case['rollouts'] if x['voxel']==v)
        env=FastEnvironment(out/record['entry']['id'],record,SimpleNamespace(contract=case['native_contract']))
        def read_only(points):
            path=env.global_root/str(env.v)/digest(points)/env.metric_key/'row.json'
            if not path.exists():raise RuntimeError('監査cache不足。Actualを再実行しない: '+str(path))
            return json.loads(path.read_text())
        env.encode=read_only
        try:
            with torch.no_grad():run=rollout(model,env,v,config,dict(temperature=2.,epsilon=.1,count_width=.02),True)[2][0]['record']
            if json_safe([a['action'] for a in run['actions']])!=[a['action'] for a in saved['actions']]:raise ValueError('再読込後の行動が不一致')
            if any(run['final'][k]!=saved['final'][k] for k in ('bits','d1_psnr','d2_psnr')):raise ValueError('保存Actualとの不一致')
            checks.append(dict(frame=record['entry']['id'],voxel=v,actions_exact=True,measurement_exact=True,new_Actual=env.actual_calls))
        finally:env.close()
    points=0
    for path in root.glob('*/validation/*/*/completed.json'):
        c=json.loads(path.read_text())
        if len(c['baseline'])!=9 or any(len(v)!=9 for v in c['methods'].values()):raise ValueError('全9点でない')
        for rows in [c['baseline']]+list(c['methods'].values()):
            for row in rows:
                if row['bits']!=8*sum(Path(s).stat().st_size for s in row['actual']['streams']):raise ValueError('物理bits不一致')
                if not np.isclose(row['bpp'],row['bits']/c['entry']['points'],rtol=1e-12):raise ValueError('bpp分母不一致')
                points+=1
    result=dict(release=str(cp),sha256=sha256(cp),replayed=checks,physical_RD_rows_checked=points,
                new_Actual=0,scope='two cached Validation points replayed after fresh load; all saved RD stream sizes verified')
    atomic_json(root/'report/model_audit.json',result);print(json.dumps(result,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);audit(p.parse_args().root)
