"""Generate transparent A/B/C tables and plots from complete measured curves."""
import argparse,json,collections
from pathlib import Path
from .analyze import summarize,initial_equivalence,read

def candidate_metrics(root,limit=None):
    h=read(Path(root)/'history.json');rows=[]
    if limit is not None:h=h[:limit]
    for r in h:
        d=read(Path(root)/f"curve_{r['curve']:06d}.json")
        for q,p in zip(r.get('bd_teachers',[]),d['points']):
            labels={c['id']:c for c in q.get('candidates',[]) if 'true_gains' in c}
            for c in p.get('candidate_details',[]):
                if c['id'] not in labels:continue
                t=labels[c['id']];a=c.get('report44_probability_audit')
                if a:
                    rows.append(dict(curve=r['curve'],q=p['q'],both=t['both_improve'],
                        log_probability_change=a['log_probability']-a['reference_log_probability'],
                        predicted_min=min(c['predicted_gain']),reference_predicted_min=min(c['report44_reference_predicted_gain'])))
    return rows

def main():
    p=argparse.ArgumentParser();p.add_argument('--a',type=Path,required=True);p.add_argument('--b',type=Path,required=True)
    p.add_argument('--c',type=Path,default=Path('/data/maejima/log/20261231/MyNet_train/195607'))
    for name in ['d','e','f']:p.add_argument('--'+name,type=Path)
    p.add_argument('--output',type=Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    roots={'A':a.a,'B':a.b,'C':a.c}
    roots.update({name.upper():getattr(a,name) for name in ['d','e','f'] if getattr(a,name) is not None})
    limit=min(len(read(root/'history.json')) for label,root in roots.items() if label!='C')
    s={k:summarize(v,limit=limit) for k,v in roots.items()};s['matched_curve_budget']=limit
    s['C_full_history_context']=summarize(a.c)
    s['initial_A_C']=initial_equivalence(a.a,a.c);s['initial_B_C']=initial_equivalence(a.b,a.c)
    for k in roots.keys()-{'C'}:
        s[k]['candidate_probability_diagnostics']=candidate_metrics(roots[k],limit=limit)
        budget=roots[k]/'actual_budget.json'
        s[k]['actual_total_full_run_including_validation']=read(budget)['used'] if budget.exists() else 0
    (a.output/'comparison.json').write_text(json.dumps(s,indent=2))
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,3,figsize=(15,4))
    for ax,key in zip(axes,('d1','d2','j_bd')):
        for label,root in roots.items():
            rows=[r for r in read(root/'validation_history.json') if r['curve']<=limit]
            ax.plot([r['training_step'] for r in rows],[r[key] for r in rows],'.-',label=label)
        ax.set_xlabel('Cumulative Training Step');ax.set_ylabel(key+' (%)');ax.legend()
    fig.tight_layout();fig.savefig(a.output/'Greedy_comparison.png');plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,4))
    for label,root in roots.items():
        rows=read(root/'history.json')[:limit]
        ax.plot([r['training_step'] for r in rows],[r['j_bd'] for r in rows],'.-',label=label)
    ax.set_xlabel('Cumulative Training Step');ax.set_ylabel('Exploratory measured J_BD (%)');ax.legend()
    fig.tight_layout();fig.savefig(a.output/'Training_comparison.png');plt.close(fig)
    print(json.dumps({k:s[k]['validation'] for k in roots},indent=2))

if __name__=='__main__':main()
