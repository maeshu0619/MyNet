"""True-only learned split of Amount-owned budgets into individual/patch edits.

Only visited permutation prefixes receive Actual credit. Rejected edits leave
their budget available; no codec gain or stored plan orders the actions.
"""
import hashlib
import time
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .conditional_joint_actor import ConditionalJointActor, OPS
from models.utils.pointcloud.conditional_patch_geometry import compile_patch, apply_compiled


class BudgetedJointActor(ConditionalJointActor):
    def __init__(self):
        super().__init__()
        self.allocation = nn.Linear(53, 15)
        self.reference_level = nn.Linear(53, 9)
        # Residual extension: deterministic initial inference preserves the
        # pretrained individual Where. Training still samples all allocations.
        nn.init.zeros_(self.allocation.weight); nn.init.zeros_(self.allocation.bias)
        nn.init.zeros_(self.arbitration[-1].weight);nn.init.zeros_(self.arbitration[-1].bias)

    def propose(self,source,pools,logits,limits,args,native_lookup,stream=0,native_global=None,operation_logits=None):
        if not self.training:return self._propose(source,pools,logits,limits,args,native_lookup,native_global,operation_logits)
        devices=[source.device.index or 0] if source.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.manual_seed((int(args.seed)+int(getattr(args,'_global_train_step',0))*65537+1237+stream*104729)&0x7fffffff)
            return self._propose(source,pools,logits,limits,args,native_lookup,native_global,operation_logits)

    def _propose(self, source, pools, logits, limits, args, native_lookup, native_global,operation_logits=None):
        from models.utils.training.joint_voxel_policy import where_prefix_log_prob
        from .conditional_patch_policy import packed,conditioned_region_logits,conditioned_site_logits,conditioned_direction_logits
        from models.utils.training.conditional_progress import progress
        from .conditional_plan_value import condition_index
        started = time.perf_counter()
        rows = source[0].detach().cpu().T.numpy().astype(np.int64)
        if not any(limits.values()):
            # Given zero Amount, every executor decision is unobserved and
            # integrates to one. Do not train Where/Patch on unused draws.
            from models.utils.loss.autonomous_native_loader import lexicographic_unique_rows
            canonical=lexicographic_unique_rows(rows)
            if canonical is None:canonical=np.unique(rows,axis=0)
            zero=source.new_zeros(())
            return source.new_tensor(canonical.T.copy()).unsqueeze(0),dict.fromkeys(OPS,0),zero,zero,[],dict(
                regions=0,individual_choices=0,rejected=0,rejection_reasons=dict.fromkeys(
                    ('conflict','absent','occupied','boundary','budget','empty'),0),
                attempted=dict.fromkeys(OPS,0),decisions=[],shared_budget=True,network_only=True,
                amount_owner='existing_joint_amount_heads',requested_counts=dict(limits),
                allocations={o:dict(patch_fraction=0.,reference_width=None,patch_budget=0) for o in OPS},
                budget_utilization=dict.fromkeys(OPS,0.),stop_decisions=0,noop=True,
                reference_widths=[2,4,8],candidate_counts={o:len(pools[o]) for o in OPS},
                zero_budget_marginalized=True,forward_seconds=time.perf_counter()-started)
        # Compact exact occupancy avoids allocating three NumPy scalars and a
        # tracked Python tuple for every input voxel on every Step.
        from models.utils.pointcloud.packed_voxel_set import PackedVoxelSet
        occupied = PackedVoxelSet(rows); touched = set(); used = dict.fromkeys(OPS, 0)
        lo, hi = rows.min(0), rows.max(0); span = np.maximum(hi-lo, 1)
        anchors = {tuple(rows[i]) for i in np.r_[rows.argmin(0), rows.argmax(0)]}
        native_global = np.zeros(40) if native_global is None else np.asarray(native_global)
        condition = [np.log2(args.sparsepcgc_voxel_size), args.sparsepcgc_scale_ae, args.sparsepcgc_scale_sr]
        inputs = source.new_tensor([condition+[limits[o]/max(len(rows),1) for o in OPS]+[0.]*7+native_global.tolist()], dtype=torch.float32)
        stage = progress(args).stage(condition_index(args), args, self.training)
        temperature = 1.-.8*stage['strength'] if self.training else 1.
        lp = self.allocation(inputs).sum()*0.; entropy = lp
        rejected = dict(conflict=0, absent=0, occupied=0, boundary=0, budget=0, empty=0)
        attempts = dict.fromkeys(OPS, 0); primitives = []; decisions = []; allocations = {}

        def choose(scores, credit=True):
            nonlocal lp, entropy
            d = Categorical(logits=scores/temperature)
            i = d.sample() if self.training else scores.argmax()
            if self.training and credit: lp=lp+d.log_prob(i); entropy=entropy+d.entropy()
            return int(i.detach().cpu())

        def order(scores, count, credit=True):
            nonlocal lp
            noise = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-7,1.-1e-7))) if self.training else 0.
            ids = torch.argsort(scores+temperature*noise, descending=True)
            ids = ids[torch.isfinite(scores[ids])]
            if self.training and credit: lp=lp+where_prefix_log_prob(scores,ids,count,1.,True,temperature)
            return ids

        def accept(old, new, kind, width=None):
            old, new = set(map(tuple,old)), set(map(tuple,new))
            changed = old ^ new
            if not changed: rejected['empty']+=1; return False
            if changed & touched: rejected['conflict']+=1; return False
            if not old <= occupied: rejected['absent']+=1; return False
            if any(p in occupied and p not in old for p in new): rejected['occupied']+=1; return False
            if old & anchors or any((np.asarray(p)<lo).any() or (np.asarray(p)>hi).any() for p in new):
                rejected['boundary']+=1; return False
            plan = compile_patch(old,new)
            if not apply_compiled(occupied,plan,limits,used): rejected['budget']+=1; return False
            touched.update(changed)
            decisions.append(dict(kind=kind,level=width,counts={o:len(v) for o,v in plan.items()}))
            for op,items in plan.items():
                for item in items:
                    rem=[item[0]] if op=='Adjust' else [item] if op=='Prune' else []
                    add=[item[1]] if op=='Adjust' else [item] if op=='Add' else []
                    primitives.append(dict(operation=op,remove_coords=[list(map(int,p)) for p in rem],
                        add_coords=[list(map(int,p)) for p in add],candidate_id='budgeted:'+hashlib.sha256(repr((op,item)).encode()).hexdigest()))
            return True

        for op_index,op in enumerate(OPS):
            allocation_logits=self.allocation(inputs).reshape(3,5)
            level_logits=self.reference_level(inputs).reshape(3,3)
            fraction=(0.,.125,.25,.5,1.)[choose(allocation_logits[op_index])]
            width=(2,4,8)[choose(level_logits[op_index],credit=int(limits[op]*fraction)>0)]
            allocations[op]=dict(patch_fraction=fraction,reference_width=width,patch_budget=int(limits[op]*fraction))
            inputs=inputs.clone();inputs[0,6+op_index]=fraction
        order_scores=self.arbitration(inputs)[0,:3]
        if operation_logits is not None:order_scores=order_scores+operation_logits.reshape(3).to(order_scores)
        op_order=order(order_scores,3,credit=False).detach().cpu().tolist()
        # Zero-budget operations cannot change occupancy or relative order of
        # active operations. The Plackett-Luce order restricted to that subset
        # has the same logits, so marginalize unused positions exactly.
        active_order=[i for i in op_order if limits[OPS[i]]>0]
        if self.training and len(active_order)>1:
            lp=lp+where_prefix_log_prob(order_scores,
                torch.as_tensor(active_order,device=order_scores.device),
                len(active_order),1.,True,temperature)
        marginal=bool(getattr(args,'conditional_marginalize_unused_regions',True))
        spatial_indexes={}
        for op_index in op_order:
            op=OPS[op_index];quota=allocations[op]['patch_budget'];width=allocations[op]['reference_width']
            if quota<=0: continue
            origins=np.unique(rows[np.linspace(0,len(rows)-1,min(len(rows),128),dtype=int)]//width*width,axis=0)
            # Sort once, then indexed local extraction (no dense 512-cell net).
            if width not in spatial_indexes:
                keys=packed(rows//width);sort=np.argsort(keys)
                spatial_indexes[width]=(keys[sort],sort)
            keys,sort=spatial_indexes[width]
            regions=[];features=[];occupancy_delta=[]
            for origin in origins:
                a,b=np.searchsorted(keys,packed([origin//width])[0],side='left'),np.searchsorted(keys,packed([origin//width])[0],side='right')
                local=rows[sort[a:b]]
                if touched:
                    changed_rows=np.asarray([p for p in touched if p in occupied],dtype=np.int64).reshape(-1,3)
                    current={tuple(p) for p in local if tuple(p) in occupied}
                    current.update(map(tuple,changed_rows[((changed_rows>=origin)&(changed_rows<origin+width)).all(1)]))
                    local=np.asarray(sorted(current),dtype=np.int64).reshape(-1,3)
                native=native_lookup(args,local) if len(local) else np.zeros(1)
                features.append(np.r_[(origin-lo)/span,np.log2(width)/3.,len(local)/width**3,
                    np.mean(native),np.std(native),np.min(native),np.max(native),
                    [len(np.unique(local//s,axis=0))/max(len(local),1) for s in (2,4,8)],condition,np.log1p(len(rows))/16.,native_global])
                regions.append(local)
                occupancy_delta.append((len(local)-(b-a))/max(b-a,1))
            encoded=self.region_encoder(source.new_tensor(np.asarray(features),dtype=torch.float32))
            remaining=encoded.new_tensor([max(limits[o]-used[o],0)/max(len(rows),1) for o in OPS])
            dynamic=torch.cat((encoded[:,:3]*remaining,encoded.new_tensor(occupancy_delta).reshape(-1,1)),dim=1)
            region_scores=conditioned_region_logits(self,encoded,dynamic,op_index)
            ranks=order(region_scores,min(len(regions),int(getattr(args,'conditional_patch_max_regions',64))),not marginal)
            consumed=0;visited=0
            for region_id in ranks[:int(getattr(args,'conditional_patch_max_regions',64))].detach().cpu().tolist():
                if consumed>=quota:break
                visited+=1
                local=np.asarray([p for p in regions[region_id] if tuple(p) in occupied and tuple(p) not in touched and tuple(p) not in anchors],dtype=np.int64).reshape(-1,3)
                if not len(local):continue
                width_origin=local.min(0)//width*width
                site=np.c_[(local-width_origin)/width,native_lookup(args,local),np.full(len(local),width/8.)]
                scores=conditioned_site_logits(self,source.new_tensor(site,dtype=torch.float32),op_index)
                count=min(len(local),quota-consumed,max(limits[op]-used[op],0))
                ids=order(scores,count)[:count].detach().cpu().tolist()
                direction=choose(conditioned_direction_logits(self,encoded[region_id],op_index))+1 if op!='Prune' else 0
                shift=np.zeros(3,dtype=int)
                if direction:shift[(direction-1)//2]=1 if direction%2 else -1
                before=used[op]
                for i in ids:
                    p=tuple(local[i]);q=tuple(local[i]+shift)
                    attempts[op]+=1
                    accept([] if op=='Add' else [p],[] if op=='Prune' else [q],'patch',width)
                consumed+=used[op]-before
            if self.training and marginal: lp=lp+where_prefix_log_prob(region_scores,ranks,visited,1.,True,temperature)
        # The same learned individual distribution spends the remainder.
        # Failures never consume Amount; no greedy codec scoring or best Plan.
        for op_index in op_order:
            op=OPS[op_index]
            scores=logits[op];ranks=order(scores,0);attempted=0
            for candidate_id in ranks.detach().cpu().tolist():
                if used[op]>=limits[op]:break
                candidate=pools[op][candidate_id];attempted+=1;attempts[op]+=1
                accept(candidate.get('remove_coords',[]),candidate.get('add_coords',[]),'individual')
            if self.training: lp=lp+where_prefix_log_prob(scores,ranks,attempted,1.,True,temperature)
        # Re-sort just the changed occupancy with integer array keys, retaining
        # exactly the canonical order of sorted(occupied), including no-op.
        from models.utils.loss.autonomous_native_loader import lexicographic_unique_rows
        changed=np.asarray(list(touched),dtype=np.int64).reshape(-1,3)
        try:
            stable=rows[~np.isin(packed(rows),packed(changed))] if len(changed) else rows
            edited=np.asarray([p for p in touched if p in occupied],dtype=np.int64).reshape(-1,3)
            result=np.concatenate((stable,edited))
            canonical=lexicographic_unique_rows(result)
            if canonical is None:canonical=np.unique(result,axis=0)
        except ValueError:canonical=np.asarray(sorted(occupied))
        final=source.new_tensor(canonical.T.copy()).unsqueeze(0)
        return final,used,lp,entropy,primitives,dict(regions=sum(d['kind']=='patch' for d in decisions),
            individual_choices=sum(d['kind']=='individual' for d in decisions),rejected=sum(rejected.values()),
            rejection_reasons=rejected,attempted=attempts,decisions=decisions,shared_budget=True,network_only=True,
            amount_owner='existing_joint_amount_heads',requested_counts=dict(limits),allocations=allocations,
            budget_utilization={o:used[o]/max(limits[o],1) for o in OPS},
            stop_decisions=0,noop=not any(used.values()),reference_widths=[2,4,8],
            candidate_counts={o:len(pools[o]) for o in OPS},forward_seconds=time.perf_counter()-started)
