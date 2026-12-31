"""Read completed greedy development evaluations; keep every frame and RD point."""
import json,csv
from pathlib import Path
OUT=Path(__file__).resolve().parent
BASE=Path('/data/maejima/log/independent_experiments')

def points(root):
    found={}
    for path in root.glob('evaluation_*.json'):
        value=json.loads(path.read_text());name=value['summary']['series']
        for p in value['points']:found[name,p['q']]=p
    return found

def main():
    root=BASE/'report44_development_initial_saved_cpu'
    initial=json.loads((root/'evaluation.json').read_text())
    ref=points(root);frames=[];rows=[];summary={}
    for e in (26,45,60):
        root=BASE/f'report44_e{e}_development8_cpu'
        if not (root/'evaluation.json').exists():continue
        result=json.loads((root/'evaluation.json').read_text())
        actual=points(root)
        assert actual.keys()==ref.keys() and len(actual)==36
        for a,b in zip(initial['series'],result['series']):
            assert a['series']==b['series']
            frames.append(dict(epsilon=e/100,frame=a['series'],initial_d1=a['d1'],d1=b['d1'],delta_d1=b['d1']-a['d1'],
                initial_d2=a['d2'],d2=b['d2'],delta_d2=b['d2']-a['d2'],initial_j=a['j_bd'],j=b['j_bd'],delta_j=b['j_bd']-a['j_bd'],
                pchip_initial=a['pchip'],pchip_after=b['pchip'],new_actual=b['new_actual']))
        changed={key:0 for key in ['prune','plan','stream','decoded','bits','d1_psnr','d2_psnr']}
        for (name,q),p in actual.items():
            r=ref[name,q];a=p['row'];b=r['row']
            for key in ['native_contract','quality_contract','normals_sha256','resolution','metric_binary_sha256']:
                assert a[key]==b[key],(name,q,key)
            flags={key:p[field]!=r[field] for key,field in [('prune','prune_hash'),('plan','final_plan_sha256'),('stream','streams_sha256'),('decoded','decoded_sha256')]}
            flags.update({key:a[key]!=b[key] for key in ['bits','d1_psnr','d2_psnr']})
            for key,val in flags.items():changed[key]+=int(val)
            rows.append(dict(epsilon=e/100,frame=name,q=q,initial_bits=b['bits'],bits=a['bits'],delta_bits=a['bits']-b['bits'],
                initial_d1_psnr=b['d1_psnr'],d1_psnr=a['d1_psnr'],delta_d1_psnr=a['d1_psnr']-b['d1_psnr'],
                initial_d2_psnr=b['d2_psnr'],d2_psnr=a['d2_psnr'],delta_d2_psnr=a['d2_psnr']-b['d2_psnr'],**{key+'_changed':v for key,v in flags.items()}))
        summary[e]=dict(d1=result['d1'],d2=result['d2'],j_bd=result['j_bd'],
            delta_d1=result['d1']-initial['d1'],delta_d2=result['d2']-initial['d2'],delta_j=result['j_bd']-initial['j_bd'],
            changed=changed,admissible=result['valid'] and result['d1']<=initial['d1']+1e-8 and result['d2']<=initial['d2']+1e-8 and result['j_bd']<initial['j_bd']-1e-8)
    for name,values in [('development_frames',frames),('development_points',rows)]:
        (OUT/(name+'.json')).write_text(json.dumps(values,indent=2))
        if values:
            with (OUT/(name+'.csv')).open('w') as f:
                w=csv.DictWriter(f,fieldnames=list(values[0]));w.writeheader();w.writerows(values)
    (OUT/'development_effects.json').write_text(json.dumps(summary,indent=2))
    print(summary)
if __name__=='__main__':main()
