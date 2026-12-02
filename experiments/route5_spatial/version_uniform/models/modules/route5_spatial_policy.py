"""同じEncoder/Policyの重みを編集配置トークンへ再利用する明示実験経路。"""
import numpy as np
import torch

from .route5_bundle_policy import BundleEditingPolicy,categorical
from ..utils.pointcloud.route5_x2_actions import SparseEditState
from ..utils.pointcloud.route5_spatial_bundles import spatial_candidates


class SpatialBundlePolicy(BundleEditingPolicy):
    def candidate_logits(self,encoded,pool,mean_control=False):
        device=encoded.level_features[0].device;parts=[];owners=[];descriptors=[];before=[];after=[];present_before=[];present_after=[]
        for index,bundle in enumerate(pool):
            idx=torch.as_tensor(bundle.token_anchors,device=device);local=[]
            for level in range(5):
                local.append(encoded.level_features[level][idx])
                if level<4:idx=encoded.hierarchy.levels[level].parent_index[idx]
            parts.append(torch.cat(local,1));owners.extend([index]*len(bundle.token_anchors));descriptors.append(bundle.descriptors)
            before.append(bundle.raw_before);after.append(bundle.raw_after);present_before.append(bundle.present_before);present_after.append(bundle.present_after)
        local=torch.cat(parts);owner=torch.tensor(owners,device=device);g=encoded.global_features[0].flatten()
        desc=torch.as_tensor(np.concatenate(descriptors),device=device,dtype=g.dtype)
        if mean_control:
            # 対照専用。同じ候補集合で旧「平均してからMLP」と比較する。
            counts=torch.bincount(owner,minlength=len(pool))[:,None]
            pooled=local.new_zeros(len(pool),160).index_add(0,owner,local)/counts
            d=desc.new_zeros(len(pool),16).index_add(0,owner,desc)/counts
            return self.policy(torch.cat((pooled,g.expand(len(pool),-1),d),1)).flatten()
        raw0=torch.as_tensor(np.concatenate(before),device=device);raw1=torch.as_tensor(np.concatenate(after),device=device)
        mask0=torch.as_tensor(np.concatenate(present_before),device=device);mask1=torch.as_tensor(np.concatenate(present_after),device=device)
        h0=self.encoder.stem(raw0.reshape(-1,59)).reshape(-1,5,32)*mask0[:,:,None]
        h1=self.encoder.stem(raw1.reshape(-1,59)).reshape(-1,5,32)*mask1[:,:,None]
        # 全体Encoderの再計算ではなく、共有stemによる局所構造差分の条件付け。
        conditioned=local+(h1-h0).flatten(1)
        scores=self.policy(torch.cat((conditioned,g.expand(len(local),-1),desc),1)).flatten()
        # 非線形処理後のlog-mean-exp。選択回数による勾配縮小ではない。
        return torch.stack([torch.logsumexp(scores[owner==i],0)-np.log(int((owner==i).sum()))for i in range(len(pool))])

    def plan(self,encoded,catalogue,generator,seed,allocation=None,ratio=.006,greedy=False,pool_size=8,native_coverage=False):
        if native_coverage:raise ValueError('新経路は固定Native確率帯で候補を選別しない')
        u=catalogue.u;allocation=self.allocation(encoded,u,generator,ratio,greedy)if allocation is None else allocation
        budget=allocation['budget'];a=allocation['Add_quota'];p=allocation['Prune_quota'];state=SparseEditState(u)
        rng=np.random.RandomState(seed);terms=[];atoms=[];bundles=[];distribution=[]
        cap=int(len(u['xyz'])*ratio);slots=min(8,max(1,int(np.ceil(budget/64))))if budget else 0;exhausted=False
        for slot in range(slots):
            aa=int(np.ceil(a/(slots-slot)));pp=int(np.ceil(p/(slots-slot)))
            if not aa and not pp:continue
            pool=spatial_candidates(catalogue,state,aa,pp,rng,budget,cap,a+p,pool_size)
            if not pool:exhausted=True;break
            logits=self.candidate_logits(encoded,pool,getattr(self,'mean_control',False));index,term,probabilities=categorical(logits,generator,greedy)
            chosen=pool[index];terms.append(term)
            for event in chosen.atoms:
                if not state.legal(event):raise RuntimeError('選択した位置と実行操作の不整合')
                state.apply(event);atoms.append(event)
            a-=chosen.add;p-=chosen.prune
            bundles.append(dict(family=chosen.family,Add=chosen.add,Prune=chosen.prune,atoms=len(chosen.atoms),candidates=len(pool),
                native_band=False,layout=chosen.layout))
            distribution.append(dict(families=[b.family for b in pool],probabilities=probabilities,chosen=index,
                logits=logits.detach().tolist(),token_counts=[len(b.token_anchors)for b in pool]))
        shared=allocation['budget_score']+allocation['composition_score'];selection=sum(terms,shared*0)
        return dict(log_probability=shared+selection,score_components=dict(budget=allocation['budget_score'],composition=allocation['composition_score'],selection=selection),
            events=atoms,selected=list(range(len(atoms))),budget=budget,Add_quota=allocation['Add_quota'],Prune_quota=allocation['Prune_quota'],
            budget_choices=allocation['budget_choices'],budget_probabilities=allocation['budget_probabilities'],composition_choices=allocation['composition_choices'],
            composition_probabilities=allocation['composition_probabilities'],decisions=len(terms),exhausted=exhausted or a+p>0,
            bundles=bundles,bundle_distributions=distribution,proposal_seed=int(seed))
