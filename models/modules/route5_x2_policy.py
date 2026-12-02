"""同じEncoder/MLPを再利用するX2構造条件付きの単一方策。"""
import math
import numpy as np
import torch
from torch.nn import functional as F

from .route5_policy import Route5VoxelEditor
from ..utils.pointcloud.route5_actions import amount_choices
from ..utils.pointcloud.route5_x2_actions import candidates,SparseEditState


class X2EditingPolicy(Route5VoxelEditor):
    def _token_logits(self,encoded,desc):
        g=encoded.global_features[0].flatten();d=torch.as_tensor(desc,dtype=g.dtype,device=g.device)
        return self.policy(torch.cat((g.new_zeros(len(d),160),g.expand(len(d),-1),d),1)).flatten()

    def act_x2(self,encoded,universe,generator,seed,ratio=.006,greedy=False,trace_scores=False):
        device=encoded.level_features[0].device;cap=int(len(universe['xyz'])*ratio)
        values=amount_choices(cap,'multiscale');desc=np.zeros((len(values),16),np.float32)
        desc[:,0]=1;desc[:,13]=np.log1p(values)/np.log1p(max(cap,1));desc[:,14]=np.array(values)==0;desc[:,15]=ratio
        def choose(logits):
            lp=torch.log_softmax(logits.to(device='cpu',dtype=torch.float64),0)
            i=int(lp.argmax())if greedy else int(torch.multinomial(lp.detach().exp(),1,generator=generator))
            return i,lp[i]
        bl=self._token_logits(encoded,desc);b,logp=choose(bl);budget=values[b];budget_logp=logp
        statistics=dict(budget_choices=values,budget_probabilities=bl.detach().double().softmax(0).cpu().tolist())
        if not budget:return dict(log_probability=logp,events=[],selected=[],budget=0,Add_quota=0,Prune_quota=0,exhausted=False,decisions=0,**statistics,
            **({'score_components':dict(budget=logp,composition=logp*0,selection=logp*0)}if trace_scores else{}))
        additions=sorted(set(int(round(budget*f))for f in (0,.125,.25,.5,.75,1.)))
        additions=[a for a in additions if a<=len(universe['add_cells']) and budget-a<=int(universe['support']['counts2'][universe['safe_cells']].sum())]
        if not additions:raise RuntimeError('操作配分の合法支持集合が空')
        desc=np.zeros((len(additions),16),np.float32);desc[:,0]=2;desc[:,1]=np.array(additions)/budget;desc[:,2]=1-desc[:,1]
        desc[:,13]=np.log1p(budget)/np.log1p(max(cap,1));desc[:,15]=ratio
        cl=self._token_logits(encoded,desc);ci,term=choose(cl);logp=logp+term;composition_logp=term;event_terms=[];aq=additions[ci];pq=budget-aq
        events=candidates(universe,aq,pq,seed);state=SparseEditState(universe);selected=[];available=np.ones(len(events),dtype=bool)
        if not events:return dict(log_probability=logp,events=events,selected=[],budget=budget,Add_quota=aq,Prune_quota=pq,exhausted=True,decisions=0,**statistics,
            **({'score_components':dict(budget=budget_logp,composition=composition_logp,selection=logp*0)}if trace_scores else{}))
        # 各bundleのGT局所埋め込みを平均。編集中の整数maskは下の記述特徴で更新する。
        anchors=np.concatenate([e.anchors for e in events]);owner=np.repeat(np.arange(len(events)),[len(e.anchors)for e in events])
        idx=torch.tensor(anchors,device=device);parts=[]
        for level in range(5):
            parts.append(encoded.level_features[level][idx])
            if level<4:idx=encoded.hierarchy.levels[level].parent_index[idx]
        local=torch.cat(parts,1);index=torch.tensor(owner,device=device)
        pooled=local.new_zeros(len(events),160).index_add(0,index,local)/torch.bincount(index,minlength=len(events))[:,None]
        g=encoded.global_features[0].flatten();base=torch.cat((pooled,g.expand(len(events),-1)),1)
        first=self.policy[0];base_pre=F.linear(base,first.weight[:,:320],first.bias)
        share=aq/budget;descriptors=np.stack([state.descriptor(e,budget,cap,budget,share)for e in events])
        parent_events={}
        for i,e in enumerate(events):
            for p in {(3,tuple(c//2))for c in e.cells}|{(4,tuple(c//4))for c in e.cells}:parent_events.setdefault(p,[]).append(i)
        source_prune={};source_add={}
        for i,e in enumerate(events):
            mapping=source_add if e.op else source_prune
            for row in (e.anchors if e.op else e.rows):mapping.setdefault(int(row),[]).append(i)
        remaining_total=budget
        # Add/Prune配分は共同確率で先に選ぶ。因果的にAdd後の構造をPruneへ渡し、
        # 最後に一つのPlanとして合成・Actual評価する。独立に最適化して足す処理ではない。
        for operation,quota in [(1,aq),(0,pq)]:
            remaining=quota
            while remaining:
                valid=available & np.array([e.op==operation and e.cost<=remaining and
                    not(e.op and e.cost==1 and e.bundle_size>1 and remaining>=e.bundle_size)for e in events])
                ids=np.flatnonzero(valid)
                if operation==0:
                    ids=np.array([i for i in ids if events[i].coarse or descriptors[i,7]==0],dtype=np.int64)
                if not len(ids):break
                descriptors[:,12]=remaining_total/max(budget,1)
                d=torch.as_tensor(descriptors[ids],device=device,dtype=base.dtype)
                pre=base_pre[torch.tensor(ids,device=device)]+F.linear(d,first.weight[:,320:],None)
                scores=self.policy[2](F.gelu(pre)).flatten();j,term=choose(scores);chosen=int(ids[j]);e=events[chosen]
                logp=logp+term;selected.append(chosen);available[chosen]=False;remaining-=e.cost;remaining_total-=e.cost
                if trace_scores:event_terms.append(term)
                parents=state.apply(e)
                if e.op:
                    for row in e.anchors:
                        available[source_add.get(int(row),[])]=False;available[source_prune.get(int(row),[])]=False
                else:
                    for row in e.rows:
                        available[source_add.get(int(row),[])]=False;available[source_prune.get(int(row),[])]=False
                affected={i for p in parents for i in parent_events.get(p,[])}
                for i in affected:
                    if not available[i]:continue
                    if not state.legal(events[i]):available[i]=False;continue
                    descriptors[i]=state.descriptor(events[i],budget,cap,remaining_total,share)
        return dict(log_probability=logp,events=events,selected=selected,budget=budget,Add_quota=aq,Prune_quota=pq,
            exhausted=remaining_total>0,decisions=len(selected),composition_choices=additions,
            composition_probabilities=cl.detach().double().softmax(0).cpu().tolist(),
            touched_X3=len(state.touched),**statistics,
            **({'score_components':dict(budget=budget_logp,composition=composition_logp,
                selection=sum(event_terms,logp*0))}if trace_scores else{}))
