"""Compare current and initial Scorer on identical rolled-out candidate inputs."""
import argparse,json
from pathlib import Path

def audit(root):
    stats=dict(curves=0,candidates=0,current_pairs=0,reference_pairs=0,pairs=0,positive=0,current_missed=0,
               reference_missed=0,current_false_positive=0,reference_false_positive=0,negative=0,
               decisions_changed=0,eligible=0,current_squared_error=0.,reference_squared_error=0.)
    for path in sorted(Path(root).glob('curve_??????.json')):
        d=json.loads(path.read_text());stats['curves']+=1
        for q,p in zip(d['summary'].get('bd_teachers',[]),d['points']):
            infos={c['id']:c for c in p['candidate_details']};truth=[0.];cur=[0.];ref=[0.]
            for c in q.get('candidates',[]):
                if 'true_gains' not in c:continue
                stats['candidates']+=1
                t=min(c['true_gains']);pred=min(c['predicted_gains']);reference=min(infos[c['id']]['report44_reference_predicted_gain'])
                truth.append(t);cur.append(pred);ref.append(reference)
                stats['current_squared_error']+=sum((a-b)**2 for a,b in zip(c['predicted_gains'],c['true_gains']))
                stats['reference_squared_error']+=sum((a-b)**2 for a,b in zip(infos[c['id']]['report44_reference_predicted_gain'],c['true_gains']))
                if t>0:stats['positive']+=1;stats['current_missed']+=pred<=0;stats['reference_missed']+=reference<=0
                if t<0:stats['negative']+=1;stats['current_false_positive']+=pred>0;stats['reference_false_positive']+=reference>0
            if len(truth)>1:
                stats['eligible']+=1;stats['decisions_changed']+=max(range(len(cur)),key=cur.__getitem__)!=max(range(len(ref)),key=ref.__getitem__)
            for i in range(len(truth)):
                for j in range(i+1,len(truth)):
                    if abs(truth[i]-truth[j])>1e-8:
                        stats['pairs']+=1;stats['current_pairs']+=(truth[i]-truth[j])*(cur[i]-cur[j])>0
                        stats['reference_pairs']+=(truth[i]-truth[j])*(ref[i]-ref[j])>0
    if stats['candidates']:
        for k in ('current','reference'):stats[k+'_rmse']=(stats[k+'_squared_error']/(2*stats['candidates']))**.5
    stats['scope']='valid counterfactual BD candidate teachers on training rollouts, not independent greedy Test'
    return stats

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    value=audit(a.run_root);a.output.write_text(json.dumps(value,indent=2));print(json.dumps(value,indent=2))
