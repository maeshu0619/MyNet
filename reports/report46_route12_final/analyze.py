"""Read completed R46/R45 physical results; never alter a Run or RD point."""
import argparse,csv,hashlib,json,math,collections
from pathlib import Path

def read(path):return json.loads(Path(path).read_text())

def summarize(root,limit=None):
    root=Path(root);h=read(root/'history.json');v=read(root/'validation_history.json')
    if limit is not None:h=h[:limit];v=[r for r in v if r['curve']<=limit]
    points=[p for i in range(1,len(h)+1) for p in read(root/f'curve_{i:06d}.json')['points']]
    candidates=[c for r in h for q in r.get('bd_teachers',[]) for c in q.get('candidates',[]) if 'true_gains' in c]
    positives=[c for c in candidates if c['both_improve']]
    pair_correct=pair_count=0;sign_good=sign_all=0
    for r in h:
        for q in r.get('bd_teachers',[]):
            pairs=[(0.,0.)]+[(min(c['true_gains']),min(c['predicted_gains'])) for c in q.get('candidates',[]) if 'true_gains' in c]
            for i,(a,p) in enumerate(pairs):
                for b,s in pairs[i+1:]:
                    if abs(a-b)>1e-8:pair_count+=1;pair_correct+=int((a-b)*(p-s)>0)
    modules={}
    for name in sorted({k for r in h for k in r.get('gradient_audit',{})}):
        rows=[r for r in h if name in r.get('gradient_audit',{})]
        modules[name]=dict(trainable=max(r['gradient_audit'][name]['trainable'] for r in rows),
            primary_active=sum(r['primary_pg_audit'][name]['nonzero']>0 for r in rows),
            updated_curves=sum(r['updates'][name]>0 for r in rows),
            max_raw_norm=max(r['gradient_audit'][name]['norm'] for r in rows),
            clipped_curves=sum(r['gradient_audit'][name]['norm']>1 for r in rows),
            max_relative_update=max((r['relative_updates'][name] or 0) for r in rows))
    result=dict(root=str(root),completed_curves=len(h),training_steps=9*len(h),
        validation=[{k:r.get(k) for k in ('curve','training_step','d1','d2','j_bd','valid')} for r in v],
        mean_training_bd={k:sum(r[k] for r in h)/len(h) for k in ('d1','d2','j_bd')} if h else {},
        actual=sum(r['new_actual'] for r in h),training_seconds=sum(r['update_seconds'] for r in h),
        observer_sampled=sum(bool(p.get('observer_sampled')) for p in points),
        unique_plan_hashes=len({p['final_plan_sha256'] for p in points}),
        eligible=sum(p['candidate_count']>0 for p in points),
        selected_edits=sum(p['candidate_count']>0 and not p['keep'] for p in points),
        candidates=len(candidates),both_positive=len(positives),
        positives_missed_sign=sum(min(c['predicted_gains'])<=0 for c in positives),
        pairwise_correct=pair_correct,pairwise_count=pair_count,modules=modules)
    return result

def initial_equivalence(a,b):
    a=Path(a);b=Path(b);checks=[]
    for path in sorted(a.glob('initial_*.json')):
        if not path.name.startswith(('initial_training_','initial_development_')):continue
        other=b/path.name
        if not other.exists():continue
        x,y=read(path),read(other)
        for p,q in zip(x['points'],y['points']):
            keys=['q','prune_hash','first_plan_hash','final_plan_sha256','streams_sha256','decoded_sha256','bits','d1_psnr','d2_psnr',
                  'observer_candidate_order_sha256','first_action','root_action','n0','n1','first_n0','first_n1']
            candidates=lambda r:[{k:c.get(k) for k in ('id','plan','proposal_probability','predicted_gain')} for c in r['candidate_details']]
            checks.append(dict(file=path.name,q=p['q'],equal=all(p.get(k)==q.get(k) for k in keys) and candidates(p)==candidates(q)))
    return dict(count=len(checks),all_equal=bool(checks) and all(v['equal'] for v in checks),checks=checks)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--runs',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();value=[summarize(r) for r in a.runs];a.output.write_text(json.dumps(value,indent=2));print(json.dumps([{k:v[k] for k in ('root','completed_curves','validation')} for v in value],indent=2))
