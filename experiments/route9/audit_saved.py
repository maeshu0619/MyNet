"""学習済みActorを再生し、保存済みActual測定との一致を検査する。追加Codec/MPEGは禁止。"""
import argparse
import csv
import json
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from utils.bdrate.io import sha256,save_json,json_safe
from experiments.route8.rd import curves,matched
from experiments.route8.selfplay_stable.experiment import aggregate
from .learning import restore,rollout
from .fast_environment import FastEnvironment,digest


def audit(root,out):
    out.mkdir(parents=True,exist_ok=False);protocol=json.loads((root/'protocol.json').read_text())
    pointer=json.loads((root/'last.json').read_text());cp=Path(pointer['checkpoint'])
    if sha256(cp)!=pointer['sha256']:raise ValueError('last checkpoint hash不一致')
    torch.set_num_threads(2);model,payload=restore(cp);config=payload['config']
    contract=json.loads((root/'native_contract.json').read_text())['contract']
    if payload['native_contract']['contract']!=contract:raise ValueError('Native条件不一致')
    tag=cp.parent.name+'_full';summary_path=root/'validation'/tag/'summary.json'
    saved=json.loads(summary_path.read_text());cases=[];checks=[];rows=[]
    for index,record in enumerate(protocol['validation']):
        folder=root/'validation'/tag/record['entry']['id'];case=json.loads((folder/'completed.json').read_text())
        if case['checkpoint_sha256']!=sha256(cp) or case['native_contract']!=contract:
            raise ValueError('評価結果のモデル/Native hash不一致')
        if len(case['baseline'])!=9 or any(len(v)!=9 for v in case['methods'].values()):raise ValueError('全9点ではない')
        env=FastEnvironment(out/record['entry']['id'],record,SimpleNamespace(contract=contract),
            metric_threads=config.get('metric_threads',2))
        def read_only_encode(points):
            path=env.global_root/str(env.v)/digest(points)/env.metric_key/'row.json'
            if not path.exists():raise RuntimeError('再生cache不足。Actual再計算は禁止: '+str(path))
            env.reused_calls+=1;return json.loads(path.read_text())
        env.encode=read_only_encode
        try:
            for v,old in zip(record['entry']['voxels'],case['rollouts']):
                with torch.no_grad():_,run,_=rollout(model,env,v,config,dict(temperature=2.,epsilon=.1,count_width=.02),greedy=True)
                # 保存処理と同じ型正規化を行う。整数tupleとJSON配列の違いは行動差ではない。
                if json_safe([a['action'] for a in run['actions']])!=[a['action'] for a in old['actions']]:
                    save_json(out/'mismatch.json',dict(source=record['entry']['id'],voxel=v,
                        expected=[a['action'] for a in old['actions']],actual=[a['action'] for a in run['actions']],
                        result_keys=dict(expected={k:old['final'][k] for k in ('bits','d1_psnr','d2_psnr')},
                            actual={k:run['final'][k] for k in ('bits','d1_psnr','d2_psnr')})))
                    raise ValueError('保存済みgreedy行動との不一致')
                if any(run['final'][k]!=old['final'][k] for k in ('bits','d1_psnr','d2_psnr')):raise ValueError('Actual関数値が不一致')
                print('MODEL_REPLAY frame=%d/%d voxel=%s exact=True' % (index+1,len(protocol['validation']),v),flush=True)
                row=run['final'];base=next(b for b in case['baseline'] if b['voxel_size']==v)
                values=dict(frame=record['entry']['id'],voxel=v,GT_bits=base['bits'],MINE_bits=row['bits'],
                    same_condition_rate_percent=100*(row['bits']/base['bits']-1))
                for metric in ('d1','d2'):
                    m=matched(case['baseline'],row,metric)
                    values.update({metric+'_GT_PSNR':base[metric+'_psnr'],metric+'_MINE_PSNR':row[metric+'_psnr'],
                        metric+'_delta_PSNR':row[metric+'_psnr']-base[metric+'_psnr'],
                        metric+'_same_quality_rate_percent':m['rate_percent'],metric+'_support_status':m['status']})
                rows.append(values)
            if env.actual_calls:raise RuntimeError('監査で新規Actualが発生')
            for points in [case['baseline']]+list(case['methods'].values()):
                for row in points:
                    if row['bits']!=8*sum(Path(s).stat().st_size for s in row['actual']['streams']):raise ValueError('総物理bits不一致')
                    if not np.isclose(row['bpp'],row['bits']/case['entry']['points'],rtol=1e-12):raise ValueError('bpp分母不一致')
            case['BD']={method:curves(case['baseline'],values) for method,values in case['methods'].items()}
            cases.append(case);checks.append(dict(frame=record['entry']['id'],replayed_points=9,actions_exact=True,
                measurement_exact=True,checkpoint_sha256=sha256(cp),new_Actual_calls=env.actual_calls))
        finally:env.close()
    computed=aggregate(cases)
    for a,b in zip(computed,saved['summary']):
        if (a['method'],a['metric'],a['interpolator'],a['valid'],a['total'])!=(b['method'],b['metric'],b['interpolator'],b['valid'],b['total']):
            raise ValueError('BD集計条件不一致')
        if a['formal_BD'] is None or not np.isclose(a['formal_BD'],b['formal_BD'],rtol=0,atol=1e-10):raise ValueError('BD再計算が不一致/無効')
    with (out/'rd_points.csv').open('x',newline='') as stream:
        writer=csv.DictWriter(stream,list(rows[0]));writer.writeheader();writer.writerows(rows)
    result=dict(checkpoint=str(cp),checkpoint_sha256=sha256(cp),optimizer_updates=payload['step'],
        cases=checks,BD=computed,new_Actual_calls=0,quality_based_reselection=False,
        scope='Existing fixed Validation; cached Actual function values; not a new independent Test')
    save_json(out/'model_audit.json',result);print(json.dumps(result,ensure_ascii=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--run-root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();audit(args.run_root,args.output)
