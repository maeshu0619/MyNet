"""Bounded current-head supervised diagnostic using only Run-generated labels."""
import json,sys,tempfile,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
import torch
from reports.report48_route12_elite.learning_audit import heads
from reports.report48_route12_elite.batch_replay import BatchReplay

def metrics(bank):
    good=[];correct=total=0;errors=[]
    actor=bank.model.second['actor'];scorer=bank.model.second['scorer']
    with torch.no_grad():
        for item in bank.entries:
            event=torch.load(str(bank.root/item['file']),map_location='cpu');labels={c['id']:c for c in event['bd_teacher'].get('candidates',[])if 'invalid'not in c}
            pairs=[(0.,0.)]
            for c in event['candidates']:
                if c['id']not in labels:continue
                t=labels[c['id']];pred=scorer(c['features'],c['x']);y=pred.new_tensor(t['true_gains']);errors.append(float((pred-y).square().mean()));pairs.append((float(y.min()),float(pred.min())))
                if t['both_improve']:
                    lp=sum(float(actor.distribution(h,x,0.,c['temperature'])[i].clamp_min(1e-30).log())for h,x,i in c['trace'])if c['trace']else None
                    good.append(dict(missed=float(pred.min())<=0,log_probability=lp))
            for i in range(len(pairs)):
                for j in range(i):
                    if abs(pairs[i][0]-pairs[j][0])<=1e-8:continue
                    total+=1;correct+=int((pairs[i][0]-pairs[j][0])*(pairs[i][1]-pairs[j][1])>0)
    return dict(rank_correct=correct,rank_total=total,good=len(good),missed=sum(g['missed']for g in good),
        mse=sum(errors)/len(errors),positive_log_probabilities=[g['log_probability']for g in good if g['log_probability']is not None])

def main():
    root=Path('/data/maejima/log/20270102/MyNet_train/072203');d=torch.load(str(root/'latest.pth'),map_location='cpu');actor,scorer=heads(d)
    args=SimpleNamespace(mode='train',learn='joint',elite_weight=.05,clip=1.,elite_observer_lr_scale=10.)
    bank=BatchReplay(root,root,SimpleNamespace(second=dict(actor=actor,scorer=scorer)),None,args,d['elite_replay'])
    opts=dict(second=torch.optim.AdamW([dict(params=list(actor.parameters()),lr=1e-4),dict(params=list(scorer.parameters()),lr=1e-3)],weight_decay=0.))
    groups={'second.actor':list(actor.parameters()),'second.scorer':list(scorer.parameters())}
    event=torch.load(str(root/bank.entries[0]['file']),map_location='cpu');before=metrics(bank);t=time.perf_counter();history=[]
    for i in range(32):
        result=bank.step('heads',event,opts,groups)
        if (i+1)%8==0:history.append(dict(updates=i+1,metrics=metrics(bank)))
    after=metrics(bank)
    result=dict(source=str(root),before=before,after=after,history=history,seconds=time.perf_counter()-t,new_actual=0,
        scope='Only additional supervised current-head updates from an already freshly learned model; not new greedy BD or a fresh full training comparison. Original checkpoint unchanged.')
    path=Path(__file__).with_name('batch_probe.json')
    with path.open('x')as f:json.dump(result,f,indent=2)
    print(json.dumps(result,indent=2))

if __name__=='__main__':main()
