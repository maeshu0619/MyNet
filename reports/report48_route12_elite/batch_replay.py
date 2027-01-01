"""Balanced measured-state minibatches for the existing Actor/Scorer heads.

Single-state residual fitting can move every state in the same direction while
hurting ranking. Pool bounded self-generated states; no new Codec labels or PG.
"""
import hashlib
import torch
from . import elite
from .final_replay import FinalReplay

class BatchReplay(FinalReplay):
    def head_loss(self,event):
        batch=event.get('_measured_state_batch')
        if batch is None:return super().head_loss(event)
        values=[];details=[];actions=[]
        for item in batch:
            value,detail=super().head_loss(item);values.append(value);details.append(detail)
            for action in detail['positive_actions']:
                actions.append(dict(action,id=str(item['curve'])+'/'+str(item['q'])+'/'+action['id']))
        average=lambda key:sum(d[key]for d in details)/len(details)
        return torch.stack(values).mean(),dict(actor_ce=average('actor_ce'),huber=average('huber'),
            ranking=average('ranking'),sign=average('sign'),positive_actions=actions,measured_states=len(batch))

    def step(self,kind,event,opts,groups):
        if kind=='heads'and self.args.learn!='first':
            # A fixed bounded archive is already limited to 32 recent/elite
            # states. All its valid measured states prevent one-q calibration
            # from drifting on the other q values. Recompute current heads.
            batch=[]
            for item in self.entries:
                if not item['has_candidates']:continue
                path=self.root/item['file']
                if not path.exists():path=self.source_root/item['file']
                if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Replay batch hash differs')
                batch.append(torch.load(str(path),map_location='cpu'))
            if batch:event=dict(event,_measured_state_batch=batch)
        return super().step(kind,event,opts,groups)

def setup(root,source_root,model,observer,args,state=None):
    if args.mode in ('evaluate','infer'):state=None
    elite.CURRENT=BatchReplay(root,source_root,model,observer,args,state)
    return elite.CURRENT
