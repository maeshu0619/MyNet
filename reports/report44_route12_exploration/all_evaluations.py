"""All completed development comparisons, including regressions at curve16."""
import csv,json,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
def main():
    initial=json.loads((BASE/'report44_development_initial_saved_cpu/evaluation.json').read_text());reference={s['series']:s for s in initial['series']}
    summary=[];frames=[]
    for e,n in [(26,8),(45,8),(60,8),(26,16)]:
        value=json.loads((BASE/f'report44_e{e}_development{n}_cpu/evaluation.json').read_text())
        row=dict(epsilon=e/100,curves=n,training_steps=n*9,**{k:value[k] for k in ('d1','d2','j_bd','valid')})
        row.update(delta_d1=value['d1']-initial['d1'],delta_d2=value['d2']-initial['d2'],delta_j=value['j_bd']-initial['j_bd'])
        row['pchip_d1']=statistics.mean(s['pchip'][0] for s in value['series']);row['pchip_d2']=statistics.mean(s['pchip'][1] for s in value['series'])
        row['mean_both_nondegrading']=row['delta_d1']<=1e-8 and row['delta_d2']<=1e-8 and row['delta_j']<-1e-8
        row['both_improving_frames']=0
        for s in value['series']:
            r=reference[s['series']];a=dict(epsilon=e/100,curves=n,frame=s['series'],d1=s['d1'],d2=s['d2'],j_bd=s['j_bd'],delta_d1=s['d1']-r['d1'],delta_d2=s['d2']-r['d2'],new_actual=s['new_actual'])
            a['both_improve']=a['delta_d1']<0 and a['delta_d2']<0;frames.append(a);row['both_improving_frames']+=int(a['both_improve'])
        summary.append(row)
    for name,rows in [('all_development_summary',summary),('all_development_frames',frames)]:
        (OUT/(name+'.json')).write_text(json.dumps(rows,indent=2))
        with (OUT/(name+'.csv')).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    after8=next(r for r in summary if r['epsilon']==.26 and r['curves']==8);after16=next(r for r in summary if r['epsilon']==.26 and r['curves']==16)
    (OUT/'extension32_decision.json').write_text(json.dumps(dict(launch32=False,reason='16 is worse than8 on both development axes and J, so the predeclared research extension gate is not met. No automatic long training.',delta_d1_16_minus8=after16['d1']-after8['d1'],delta_d2_16_minus8=after16['d2']-after8['d2'],delta_j_16_minus8=after16['j_bd']-after8['j_bd']),indent=2))
if __name__=='__main__':main()
