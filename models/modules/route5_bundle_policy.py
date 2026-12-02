"""旧18,112 parameterをそのまま使う少数Bundleの確率方策。"""
import numpy as np
import torch

from .route5_x2_policy import X2EditingPolicy
from ..utils.pointcloud.route5_actions import amount_choices
from ..utils.pointcloud.route5_x2_actions import SparseEditState
from ..utils.pointcloud.route5_bundles import propose_bundles


def categorical(logits,generator,greedy=False):
    lp=logits.to(device='cpu',dtype=torch.float64).log_softmax(0)
    i=int(lp.argmax())if greedy else int(torch.multinomial(lp.detach().exp(),1,generator=generator))
    return i,lp[i],lp.detach().exp().tolist()


class BundleEditingPolicy(X2EditingPolicy):
    def allocation(self,encoded,u,generator,ratio=.006,greedy=False):
        cap=int(len(u['xyz'])*ratio);values=amount_choices(cap,'multiscale');d=np.zeros((len(values),16),np.float32)
        d[:,0]=1;d[:,13]=np.log1p(values)/np.log1p(max(cap,1));d[:,14]=np.array(values)==0;d[:,15]=ratio
        i,bs,bp=categorical(self._token_logits(encoded,d),generator,greedy);budget=values[i]
        additions=sorted(set(round(budget*f)for f in (0,.125,.25,.5,.75,1)))
        if not budget:cs=bs*0;cp=[1.];a=0
        else:
            d=np.zeros((len(additions),16),np.float32);d[:,0]=2;d[:,1]=np.array(additions)/budget;d[:,2]=1-d[:,1]
            d[:,13]=np.log1p(budget)/np.log1p(max(cap,1));d[:,15]=ratio
            i,cs,cp=categorical(self._token_logits(encoded,d),generator,greedy);a=additions[i]
        return dict(budget=budget,Add_quota=a,Prune_quota=budget-a,budget_score=bs,composition_score=cs,
            budget_choices=values,budget_probabilities=bp,composition_choices=additions,composition_probabilities=cp)

    def plan(self,encoded,catalogue,generator,seed,allocation=None,ratio=.006,greedy=False,pool_size=16,native_coverage=False):
        u=catalogue.u;allocation=self.allocation(encoded,u,generator,ratio,greedy)if allocation is None else allocation
        budget=allocation['budget'];a=allocation['Add_quota'];p=allocation['Prune_quota'];state=SparseEditState(u)
        rng=np.random.RandomState(seed);terms=[];atoms=[];bundles=[];distribution=[];exhausted=False
        cap=int(len(u['xyz'])*ratio);slots=min(8,max(1,int(np.ceil(budget/64))))if budget else 0
        for slot in range(slots):
            left=slots-slot;aa=int(np.ceil(a/left));pp=int(np.ceil(p/left))
            if not aa and not pp:continue
            pool=propose_bundles(catalogue,state,aa,pp,rng,budget,cap,a+p,allocation['Add_quota']/budget,pool_size,native_coverage)
            if not pool:exhausted=True;break
            anchors=np.concatenate([b.anchors for b in pool]);owner=np.repeat(np.arange(len(pool)),[len(b.anchors)for b in pool])
            idx=torch.tensor(anchors,device=encoded.level_features[0].device);parts=[]
            for level in range(5):
                parts.append(encoded.level_features[level][idx])
                if level<4:idx=encoded.hierarchy.levels[level].parent_index[idx]
            local=torch.cat(parts,1);index=torch.tensor(owner,device=local.device)
            pooled=local.new_zeros(len(pool),160).index_add(0,index,local)/torch.bincount(index,minlength=len(pool))[:,None]
            g=encoded.global_features[0].flatten();desc=torch.as_tensor(np.stack([b.descriptor for b in pool]),device=g.device)
            logits=self.policy(torch.cat((pooled,g.expand(len(pool),-1),desc),1)).flatten()
            i,term,probabilities=categorical(logits,generator,greedy);chosen=pool[i];terms.append(term)
            for event in chosen.atoms:
                if not state.legal(event):raise RuntimeError('選択Bundleに非合法な原子操作')
                state.apply(event);atoms.append(event)
            a-=chosen.add;p-=chosen.prune;bundles.append(dict(family=chosen.family,Add=chosen.add,Prune=chosen.prune,atoms=len(chosen.atoms),candidates=len(pool),native_band=chosen.native_band))
            distribution.append(dict(families=[b.family for b in pool],probabilities=probabilities,chosen=i))
        shared=allocation['budget_score']+allocation['composition_score'];selection=sum(terms,shared*0)
        return dict(log_probability=shared+selection,score_components=dict(budget=allocation['budget_score'],composition=allocation['composition_score'],selection=selection),
            events=atoms,selected=list(range(len(atoms))),budget=budget,Add_quota=allocation['Add_quota'],Prune_quota=allocation['Prune_quota'],
            budget_choices=allocation['budget_choices'],budget_probabilities=allocation['budget_probabilities'],composition_choices=allocation['composition_choices'],
            composition_probabilities=allocation['composition_probabilities'],decisions=len(terms),exhausted=exhausted or a+p>0,
            bundles=bundles,bundle_distributions=distribution,proposal_seed=int(seed))
