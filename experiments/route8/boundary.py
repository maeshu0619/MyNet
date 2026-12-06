"""v=2の上側境界に限った仮説検証。Valの改善確認前に候補規則を変更しない。"""
import argparse,json
from pathlib import Path
from experiments.route8.data import registry,frame_for
from experiments.route8.rd import score,curves
from utils.bdrate.io import save_json

def check(root,repair=False):
    root=Path(root);output=root/('boundary_validation_repaired.json' if repair else 'boundary_validation.json')
    if output.exists():return json.loads(output.read_text())
    cases=[]
    for record in registry(root):
        e=record['entry']
        if e['role'] not in ('validation_8i','validation_mixed'):continue
        f=frame_for(record)
        try:
            f.prepare();v=e['voxels'][4];inp=f.inputs(v);teacher=json.loads((f.root/'teacher.json').read_text())
            choices=[]
            for r0,r1 in ((1.15,1.10),(1.20,1.15)):
                n0,n1=round(inp['n0']*r0),round(inp['n1']*r1)
                if inp['n2']<=n1<=8*inp['n2'] and n1<=n0<=8*n1:
                    choices.append(dict(kind='Count',n0=n0,n1=n1,ratio0=n0/inp['n0'],ratio1=n1/inp['n1']))
            direct=f.direct(v,choices);rows=[]
            for a,q in zip(choices,direct):
                actual=f.actual(v,a,allow_repair=repair)
                if actual is None:rows.append(dict(action=a,status='infeasible'));continue
                mine=[actual if r['voxel_size']==v else r for r in teacher['mine']]
                bd=curves(f.base,mine)
                improved=all(bd[m]['akima']['status']=='ok' and bd[m]['akima']['bd_rate_percent']<teacher['BD'][m]['akima']['bd_rate_percent'] for m in ('d1','d2'))
                rows.append(dict(action=a,Actual=actual,BD=bd,improves_both_Actual_BD=improved,
                    direct_d1_psnr=q['d1_psnr'],direct_d2_psnr=q['d2_psnr']))
            cases.append(dict(entry=e,Teacher_BD=teacher['BD'],rows=rows))
        finally:f.close()
    result=dict(cases=cases,adoption='not automatic; both-metric Actual validation required before changing candidate rule',
        prior_evidence='v2 D1 optima at ratio0=1.1/ratio1=1.05; older low-N1 and Add-count failures not repeated',
        training_data_or_test_used=False)
    save_json(output,result)
    for c in cases:print(c['entry']['dataset'],c['entry']['sequence'],[(r.get('improves_both_Actual_BD'),r.get('action')) for r in c['rows']],flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--repair',action='store_true');a=p.parse_args();check(a.root,a.repair)
