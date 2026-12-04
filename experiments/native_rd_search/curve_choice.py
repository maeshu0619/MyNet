"""実測済み合法候補の9点協調RDO。端点を固定し、品質範囲の変更で利得を作らない。"""
import argparse
import math
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from experiments.native_rd_search.pilot import load,score
from experiments.route6_diagnosis.run import curves
from utils.bdrate.io import save_json


def objective(base,rows):
    values=curves(base,rows)
    if any(v['status']!='ok'for by_method in values.values()for v in by_method.values()):return math.inf,values
    return max(v['bd_rate_percent']for by_method in values.values()for v in by_method.values()),values


def optimize(base,local,pools,max_sweeps=3):
    current=list(local);value,before=objective(base,current);trace=[];evaluations=1
    if not math.isfinite(value):return dict(status='invalid local RD curve',before=before)
    # v=1/4端点は変えず、全9点と積分区間を維持する。内部7点だけを協調させる。
    for sweep in range(max_sweeps):
        changed=False
        for i in range(1,8):
            best=current[i];best_value=value
            for candidate in pools[i]:
                worst,matched=score(base,candidate)
                # GT支持範囲内でD1/D2の両方が同品質非悪化の実測候補だけを採用可能にする。
                if worst is None or worst>0:continue
                proposed=list(current);proposed[i]=candidate;v,details=objective(base,proposed);evaluations+=1
                if v<best_value:best=candidate;best_value=v
            if best_value<value:
                trace.append(dict(sweep=sweep,voxel=base[i]['voxel_size'],before=value,after=best_value,
                    bits=best['bits'],d1_psnr=best['d1_psnr'],d2_psnr=best['d2_psnr']))
                current[i]=best;value=best_value;changed=True
        if not changed:break
    after=curves(base,current)
    for m in ('d1','d2'):
        for interpolation in ('akima','pchip'):
            if (before[m][interpolation]['psnr_low'],before[m][interpolation]['psnr_high'])!=(
                    after[m][interpolation]['psnr_low'],after[m][interpolation]['psnr_high']):
                raise RuntimeError('協調選択で積分区間が変化')
    return dict(status='ok',mine=current,BD=after,before=before,trace=trace,curve_evaluations=evaluations,
        endpoint_policy='v1/v4のlocal RDO選択を固定。9点/共通品質範囲を変更しない。',
        selection='実装されたEncoder curve-RDO。GTと保存Actual候補を使用。Oracle上限/Network単独性能ではない。')


def finalize(root,extra_roots=(),sweeps=3):
    root=Path(root);completed=load(root/'completed.json');cases=[]
    for case in completed['cases']:
        source=Path(case['source']);base=case['baseline'];local=case['mine'];pools=[]
        for b,row in zip(base,local):
            v=b['voxel_size'];candidates=[b,row]
            for parent in [root]+list(map(Path,extra_roots)):
                for name in ('results','count_results','coarse_results'):
                    p=parent/name/source.stem/str(v)/'options.json'
                    if p.exists():candidates+=load(p)
            # 全候補は実streamを持つActualまたは無編集測定値。直接SRのみの予測候補は混ぜない。
            unique={}
            for r in candidates:
                key=(r['bits'],r['d1_psnr'],r['d2_psnr'])
                if key not in unique:unique[key]=r
            pools.append(list(unique.values()))
        result=optimize(base,local,pools,sweeps)
        if result['status']!='ok':raise RuntimeError(result['status'])
        selected=[]
        for before,row in zip(local,result['mine']):
            selected.append(dict(row,encoder_search_seconds=before.get('encoder_search_seconds'),
                direct_candidates=before.get('direct_candidates'),actual_finalists=before.get('actual_finalists'),
                selected_component_method=row.get('method','NoEdit'),method='Curve_RDO'))
        output=dict(case,mine=selected,local_mine=local,BD_RDO=result['BD'],curve_RDO=result)
        save_json(root/('final_curve_'+source.stem+'.json'),output);cases.append(output)
        print('CURVE_RDO',source.stem,{m:result['BD'][m]['akima']['bd_rate_percent']for m in ('d1','d2')},flush=True)
    final=dict(completed,cases=cases,pointwise_completion='completed.json preserved',curve_rdo=True)
    save_json(root/'final_completed.json',final)
    return final


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--actual',type=Path,required=True);p.add_argument('--extra-roots',type=Path,nargs='*',default=[])
    p.add_argument('--sweeps',type=int,default=3);a=p.parse_args();finalize(a.actual,a.extra_roots,a.sweeps)
