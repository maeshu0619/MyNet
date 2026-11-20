"""Sparse hierarchical joint edits; one completed Plan, no codec gain search.

Individual candidates and 2/4/8-voxel regions compete at every decision.
Only occupied sites of the chosen region are decoded; a wide field does not
allocate a dense 512-cell neural output. Budget and occupancy are shared.
"""
import hashlib
import math
import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .conditional_patch_policy import packed
from models.utils.pointcloud.conditional_patch_geometry import compile_patch,apply_compiled

OPS=('Add','Prune','Adjust')


class ConditionalJointActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.region_encoder=nn.Sequential(nn.Linear(56,48),nn.SiLU(),nn.Linear(48,48),nn.SiLU())
        self.region_where=nn.Linear(48,1)
        self.region_state=nn.Linear(4,1)
        self.direction=nn.Linear(48,9) # no-op, six shifts, joint Prune, joint Add
        self.amount=nn.Linear(48,6) # fraction of occupied sites, not field volume
        self.arbitration=nn.Sequential(nn.Linear(53,32),nn.SiLU(),nn.Linear(32,7))
        self.single_amount=nn.Linear(53,7)
        self.site_where=nn.Sequential(nn.Linear(5,32),nn.SiLU(),nn.Linear(32,1))

    def propose(self,source,pools,logits,limits,args,native_lookup,stream=0,native_global=None):
        if not self.training:return self._propose(source,pools,logits,limits,args,native_lookup,native_global)
        devices=[source.device.index or 0] if source.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed((int(args.seed)+int(getattr(args,'_global_train_step',0))*65537+1237+stream*104729)&0x7fffffff)
            return self._propose(source,pools,logits,limits,args,native_lookup,native_global)

    def _propose(self,source,pools,logits,limits,args,native_lookup,native_global):
        started=time.perf_counter()
        from models.utils.training.joint_voxel_policy import where_prefix_log_prob
        from models.utils.training.conditional_progress import progress
        from .conditional_plan_value import condition_index
        rows=source[0].detach().cpu().T.numpy().astype(np.int64)
        original_keys=np.sort(packed(rows))
        occupied=set(map(tuple,rows));used={op:0 for op in OPS};touched=set();primitives=[]
        lower,upper=rows.min(0),rows.max(0);span=np.maximum(upper-lower,1)
        # Coordinate-order coverage, never codec gain sorting.
        anchors=rows[np.linspace(0,len(rows)-1,min(128,len(rows)),dtype=int)]
        regions=[];features=[]
        condition=[np.log2(args.sparsepcgc_voxel_size),args.sparsepcgc_scale_ae,args.sparsepcgc_scale_sr]
        native_global=np.zeros(40) if native_global is None else np.asarray(native_global)
        for width in (2,4,8):
            keys=packed(rows//width);order=np.argsort(keys);sorted_keys=keys[order]
            for origin in np.unique(anchors//width*width,axis=0):
                key=packed([origin//width])[0]
                start,end=np.searchsorted(sorted_keys,key,side='left'),np.searchsorted(sorted_keys,key,side='right')
                local=rows[order[start:end]]
                native=native_lookup(args,local) if len(local) else np.zeros(1)
                child=len(np.unique(local//2,axis=0)) if len(local) else 0
                feat=np.r_[((origin-lower)/span),math.log2(width)/3.,len(local)/width**3,
                    np.mean(native),np.std(native),np.min(native),np.max(native),
                    child/max(len(local),1),len(np.unique(local//4,axis=0))/max(len(local),1),
                    len(np.unique(local//8,axis=0))/max(len(local),1),condition,math.log1p(len(rows))/16.]
                regions.append((origin,width,local));features.append(np.r_[feat,native_global])
        encoded=self.region_encoder(source.new_tensor(np.asarray(features),dtype=torch.float32))
        region_logits=self.region_where(encoded).flatten()
        stage=progress(args).stage(condition_index(args),args,self.training)
        temperature=1.-.8*stage['strength'] if self.training else 1.
        lp=region_logits.sum()*0.;entropy=lp
        selected_regions=set();selected_individual={op:set() for op in OPS}
        nregions=0;single_count=0;rejected=0;decisions=[]

        def choose(scores):
            nonlocal lp,entropy
            distribution=Categorical(logits=scores/temperature)
            index=distribution.sample() if self.training else scores.argmax()
            if self.training:lp=lp+distribution.log_prob(index);entropy=entropy+distribution.entropy()
            return int(index.detach().cpu())

        for step in range(int(getattr(args,'conditional_joint_decisions',24))):
            remaining=[max(limits[op]-used[op],0)/max(len(rows),1) for op in OPS]
            inputs=source.new_tensor([condition+remaining+[used[op]/max(len(rows),1) for op in OPS]
                +[step/max(int(getattr(args,'conditional_joint_decisions',24)),1),nregions/24.,single_count/24.,len(touched)/max(len(rows),1)]+native_global.tolist()],dtype=torch.float32)
            mode_logits=self.arbitration(inputs)[0]
            mask=[bool(torch.isfinite(logits[op]).any()) and used[op]<limits[op] for op in OPS]+[any(remaining)]*3+[True]
            mode_logits=mode_logits.masked_fill(~torch.tensor(mask,device=source.device),float('-inf'))
            mode=choose(mode_logits)
            if mode==6:break
            if mode<3:
                op=OPS[mode];scores=logits[op].clone()
                if selected_individual[op]:scores[list(selected_individual[op])]=float('-inf')
                if not bool(torch.isfinite(scores).any()):continue
                number=(0,1,4,16,64,256,max(limits[op]-used[op],0))[choose(self.single_amount(inputs)[0])]
                number=min(number,int(torch.isfinite(scores).sum()),max(limits[op]-used[op],0))
                if not number:continue
                perturb=(-torch.log(-torch.log(torch.rand_like(scores).clamp(1e-7,1-1e-7)))) if self.training else 0.
                order=torch.argsort(scores+temperature*perturb,descending=True)
                order=order[torch.isfinite(scores[order])]
                if self.training:lp=lp+where_prefix_log_prob(scores,order,number,1.,True,temperature)
                old=set();new=set()
                for index in order[:number].detach().cpu().tolist():
                    selected_individual[op].add(index)
                    candidate=pools[op][index]
                    rem=set(map(tuple,candidate.get('remove_coords',[])))
                    add=set(map(tuple,candidate.get('add_coords',[])))
                    if (rem|add)&(old|new|touched) or not rem<=occupied or (add&(occupied-rem)):
                        rejected+=1;continue
                    old.update(rem);new.update(add)
                # Candidate coordinate lists are the authoritative primitive
                # payload, independent of any old incumbent selection.
                if not old and not new:
                    rejected+=1;continue
                plan=compile_patch(old,new);kind='individual';single_count+=1
            else:
                width=(2,4,8)[mode-3]
                legal=torch.tensor([w==width and j not in selected_regions for j,(_,w,_) in enumerate(regions)],device=source.device)
                if not bool(legal.any()):continue
                delta=np.zeros(len(regions))
                if touched:
                    changed_rows=np.asarray(list(touched),dtype=np.int64)
                    positions=np.searchsorted(original_keys,packed(changed_rows));safe=positions.clip(0,len(original_keys)-1)
                    signs=np.where((positions<len(original_keys))&(original_keys[safe]==packed(changed_rows)),-1.,1.)
                    for j,(origin_j,width_j,local_j) in enumerate(regions):
                        mask_j=((changed_rows>=origin_j)&(changed_rows<origin_j+width_j)).all(1)
                        delta[j]=float(signs[mask_j].sum())/max(len(local_j),1)
                state_inputs=np.c_[np.tile(remaining,(len(regions),1)),delta]
                dynamic_logits=region_logits+self.region_state(source.new_tensor(state_inputs,dtype=torch.float32)).flatten()
                index=choose(dynamic_logits.masked_fill(~legal,float('-inf')));selected_regions.add(index)
                origin,width,original_local=regions[index]
                current={tuple(p) for p in original_local if tuple(p) in occupied}
                current.update(p for p in touched if p in occupied and ((np.asarray(p)>=origin)&(np.asarray(p)<origin+width)).all())
                local=np.asarray(sorted(current),dtype=np.int64).reshape(-1,3)
                if not len(local):continue
                updated=features[index].copy();native=native_lookup(args,local)
                updated[4]=len(local)/width**3
                updated[5:9]=[np.mean(native),np.std(native),np.min(native),np.max(native)]
                updated[9:12]=[len(np.unique(local//factor,axis=0))/len(local) for factor in (2,4,8)]
                local_encoded=self.region_encoder(source.new_tensor(updated,dtype=torch.float32))
                direction=choose(self.direction(local_encoded));amount=choose(self.amount(local_encoded))
                count=int(round(len(local)*(0.,.125,.25,.5,.75,1.)[amount]))
                if direction==0 or count==0:continue
                relative=(local-origin)/width;native=native_lookup(args,local)
                site_input=np.c_[relative,native,np.full(len(local),width/8.)]
                score=self.site_where(source.new_tensor(site_input,dtype=torch.float32)).flatten()
                random=(-torch.log(-torch.log(torch.rand_like(score).clamp(1e-7,1-1e-7)))) if self.training else 0.
                order=torch.argsort(score+temperature*random,descending=True)
                if self.training:lp=lp+where_prefix_log_prob(score,order,count,1.,True,temperature)
                chosen=local[order[:count].detach().cpu().numpy()]
                if direction==7:
                    old=set(map(tuple,chosen));new=set()
                else:
                    move=choose(self.direction(local_encoded)[1:7])+1 if direction==8 else direction
                    shift=np.zeros(3,dtype=int);shift[(move-1)//2]=1 if move%2 else -1
                    old=set() if direction==8 else set(map(tuple,chosen))
                    # Only the changed sites need membership checks; avoid
                    # copying a million-voxel stationary set for every patch.
                    new={tuple(p) for p in chosen+shift if tuple(p) not in occupied or tuple(p) in old}
                plan=compile_patch(old,new);kind='patch';nregions+=1
            changed=set(plan['Prune'])|set(plan['Add'])|{p for pair in plan['Adjust'] for p in pair}
            if not changed:continue
            if changed&touched or any((np.asarray(p)<=lower).any() or (np.asarray(p)>=upper).any() for p in changed):
                rejected+=1;continue
            if not apply_compiled(occupied,plan,limits,used):rejected+=1;continue
            touched.update(changed);decisions.append(dict(kind=kind,level=(None if mode<3 else width),counts={k:len(v) for k,v in plan.items()}))
            for op,items in plan.items():
                for item in items:
                    rem=[list(map(int,item[0]))] if op=='Adjust' else [list(map(int,item))] if op=='Prune' else []
                    add=[list(map(int,item[1]))] if op=='Adjust' else [list(map(int,item))] if op=='Add' else []
                    primitives.append(dict(operation=op,remove_coords=rem,add_coords=add,
                        candidate_id='joint:'+hashlib.sha256(repr((op,item)).encode()).hexdigest()))
        final=source.new_tensor(np.asarray(sorted(occupied)).T.copy()).unsqueeze(0)
        return final,used,lp,entropy,primitives,dict(regions=nregions,individual_choices=single_count,rejected=rejected,
            decisions=decisions,shared_budget=True,network_only=True,reference_widths=[2,4,8],
            candidate_counts={op:len(pools[op]) for op in OPS},forward_seconds=time.perf_counter()-started)
