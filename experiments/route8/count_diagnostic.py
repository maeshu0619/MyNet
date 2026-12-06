"""Validationの保存済み候補からCount空間の改善余地を調べる。推論成果ではない。"""
import argparse,json
from pathlib import Path
from experiments.route8.rd import curves,optimize
from utils.bdrate.io import save_json

def diagnose(root):
    root=Path(root);output=root/'count_space_validation.json'
    if output.exists():return json.loads(output.read_text())
    cases=[]
    for p in sorted((root/'prepared').glob('*.json')):
        d=json.loads(p.read_text());record=d['record'];e=record['entry']
        if e['role'] not in ('validation_8i','validation_mixed'):continue
        teacher=json.loads((Path(record['folder'])/'teacher.json').read_text());pools=[];separate={m:[] for m in ('d1','d2')}
        for row in sorted(d['entries']['unified'],key=lambda r:json.loads(Path(r['metadata']).read_text())['voxel']):
            meta=json.loads(Path(row['metadata']).read_text());v=meta['voxel'];pool=[]
            for i,(action,quality) in enumerate(zip(meta['choices'],meta['quality_labels_only'])):
                pool.append(dict(quality,**action,voxel_size=v,bpp=quality['bits']/e['points'],diagnostic_candidate_index=i))
            pools.append(pool)
            count_rows=[r for r in pool if r['kind']!='NoEdit']
            for metric in ('d1','d2'):
                separate[metric].append(max(count_rows,key=lambda r:r[metric+'_psnr']))
        coordinated=optimize(teacher['baseline'],teacher['mine'],pools,3)
        cases.append(dict(entry=e,Teacher_BD=teacher['BD'],
            coordinated_reference_bit_diagnostic=coordinated,
            separate_metric_optimism={m:dict(points=rs,BD=curves(teacher['baseline'],rs)[m]) for m,rs in separate.items()},
            trust='Native直接SR + Prune参照bits。全候補の合法X0/Actualは未確認。各metric最良は別Plan。数学的最適保証/Network成果/Actual最終評価ではない。'))
    result=dict(cases=cases,training_or_test_data_used=False,scope='fixed Validation only; all9 retained; no extrapolation',
        purpose='Countのみの有限候補空間の診断。新Networkを増やす根拠にはせず、必要なActual確認を選ぶ。')
    save_json(output,result);return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    result=diagnose(a.root)
    for d in result['cases']:
        print(d['entry']['dataset'],d['entry']['sequence'],{m:r['BD']['akima']['bd_rate_percent'] for m,r in d['separate_metric_optimism'].items()},flush=True)
