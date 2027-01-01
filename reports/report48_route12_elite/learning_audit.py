"""Current versus initial heads on identical SELF-generated measured states."""
import argparse,hashlib,json,statistics,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from experiments.route12.adaptive_actor import ContextActor
from experiments.route10.preview import Scorer

def heads(checkpoint):
    actor=ContextActor();scorer=Scorer()
    for name,model in [('actor',actor),('scorer',scorer)]:
        prefix='second.'+name+'.'
        model.load_state_dict({k[len(prefix):]:v for k,v in checkpoint['model'].items()if k.startswith(prefix)})
        model.eval()
    return actor,scorer

def audit(root):
    initial=torch.load(str(root/'initial.pth'),map_location='cpu');latest=torch.load(str(root/'latest.pth'),map_location='cpu')
    first=heads(initial);last=heads(latest);records=[];ranks=[dict(correct=0,total=0),dict(correct=0,total=0)];hashes={}
    with torch.no_grad():
        for path in sorted((root/'elite_replay').glob('*.pth')):
            hashes[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();event=torch.load(str(path),map_location='cpu')
            labels={c['id']:c for c in event['bd_teacher'].get('candidates',[])if 'invalid'not in c}
            outputs=[[(0.,0.)],[(0.,0.)]]
            for c in event['candidates']:
                target=labels.get(c['id'])
                if target is None:continue
                values=[]
                for actor,scorer in (first,last):
                    lp=sum(float(actor.distribution(h,x,0.,c['temperature'])[i].clamp_min(1e-30).log())for h,x,i in c['trace'])if c.get('trace')else None
                    values.append(dict(log_probability=lp,prediction=scorer(c['features'],c['x']).tolist()))
                for i,v in enumerate(values):outputs[i].append((min(target['true_gains']),min(v['prediction'])))
                records.append(dict(curve=event['curve'],q=event['q'],id=c['id'],both_improve=target['both_improve'],
                    true_gains=target['true_gains'],initial=values[0],latest=values[1],
                    delta_log_probability=values[1]['log_probability']-values[0]['log_probability']if values[0]['log_probability']is not None else None))
            for i,items in enumerate(outputs):
                for a in range(len(items)):
                    for b in range(a):
                        if abs(items[a][0]-items[b][0])<1e-8:continue
                        ranks[i]['total']+=1;ranks[i]['correct']+=int((items[a][0]-items[b][0])*(items[a][1]-items[b][1])>0)
    good=[r for r in records if r['both_improve']];deltas=[r['delta_log_probability']for r in good if r['delta_log_probability']is not None]
    probes=[]
    for r in latest['records']:
        for u in r.get('elite_replay',{}).get('updates',[]):
            if u.get('kind')=='observer':probes.append(dict(curve=r['curve'],**u))
    return dict(run=str(root),curves=len(latest['records']),measured_candidates=len(records),positive_candidates=len(good),
        positive_probability_increases=sum(d>1e-9 for d in deltas),positive_probability_decreases=sum(d< -1e-9 for d in deltas),
        positive_mean_delta_log_probability=statistics.mean(deltas)if deltas else None,
        scorer_false_negative_initial=sum(min(r['initial']['prediction'])<=0 for r in good),
        scorer_false_negative_latest=sum(min(r['latest']['prediction'])<=0 for r in good),scorer_rank_initial=ranks[0],scorer_rank_latest=ranks[1],
        observer_replay_steps=probes,observations=records,input_sha256=hashes,
        scope='Same saved self-generated TRAIN states; current forward of heads, not stale PG. No unseen Test or greedy BD claim.')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=audit(a.run)
    with a.output.open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps({k:v for k,v in result.items()if k not in ('observations','input_sha256','observer_replay_steps')},indent=2))

if __name__=='__main__':main()
