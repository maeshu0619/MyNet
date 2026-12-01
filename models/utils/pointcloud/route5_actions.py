"""Route5 neutral candidate support and exact legal autoregressive execution.

The bounded menu is sampled uniformly, independently of policy parameters.
It does not rank quality/rate or inspect an Actual result. Each training step
may see another menu; inference uses a fixed reproducible menu from its input.
"""
from dataclasses import dataclass
import numpy as np
import torch

from ...modules.executable_voxel_plan import (
    ExecutableVoxelPlanBuilder, apply_selected_executable_plan, PRUNE, ADD, ADJUST,
)
from .autonomous_context_arrays import RowIndex


@dataclass
class ActionMenu:
    removes: tuple
    anchors: np.ndarray
    targets: np.ndarray
    levels: np.ndarray
    costs: np.ndarray
    descriptors: torch.Tensor
    prune_incidence: dict
    add_incidence: dict
    maximum_charge: int


def prepare_support(hierarchy):
    coords=hierarchy.levels[0].coordinates[:,1:].cpu().numpy()
    p1=hierarchy.levels[0].parent_index.cpu().numpy()
    p2=hierarchy.levels[1].parent_index.cpu().numpy()[p1]
    return dict(coords=coords,p1=p1,p2=p2,counts1=np.bincount(p1),counts2=np.bincount(p2),
        occupied=RowIndex(coords),parent1=RowIndex(hierarchy.levels[1].coordinates[:,1:].cpu().numpy()),
        parent2=RowIndex(hierarchy.levels[2].coordinates[:,1:].cpu().numpy()))


def build_menu(hierarchy, max_ratio=.006, family_limit=512, seed=0, support=None):
    if len(hierarchy.batch_ids)!=1 or hierarchy.batch_ids.item()!=0:
        raise ValueError('Route5 Actual training uses one cloud, Native batch0')
    if not 0<max_ratio<=.03 or family_limit<1:raise ValueError('Invalid operation cap/menu size')
    support=prepare_support(hierarchy)if support is None else support
    coords=support['coords']
    n=len(coords);cap=int(n*max_ratio);rng=np.random.RandomState(seed)
    lower=coords.min(0);upper=coords.max(0)
    boundary=((coords==lower)|(coords==upper)).any(1)
    p1=support['p1'];p2=support['p2'];counts1=support['counts1'];counts2=support['counts2']
    removes=[];anchors=[];targets=[];levels=[];descriptors=[]
    def take(indices):
        return indices if len(indices)<=family_limit else rng.choice(indices,family_limit,replace=False)
    def append(source,anchor,target,level):
        cost=len(source)if len(source)else 1
        if cost>cap:return
        delta0=-len(source)if len(source)else 1
        delta1=delta2=0
        if len(source):
            delta1=-sum(v==counts1[k] for k,v in zip(*np.unique(p1[source],return_counts=True)))
            delta2=-sum(v==counts2[k] for k,v in zip(*np.unique(p2[source],return_counts=True)))
        else:
            # GT-relative structural observations, NOT a simultaneous-plan rate label.
            delta1=int(support['parent1'].find((target//2)[None])[0]<0)
            delta2=int(support['parent2'].find((target//4)[None])[0]<0)
        d=np.zeros(16,dtype=np.float32);d[1 if not len(source)else 2]=1
        d[3:10]=[level/2,cost/64,delta0/64,delta1/8,delta2,counts1[p1[anchor]]/8,counts2[p2[anchor]]/64]
        if not len(source):d[10:13]=target-coords[anchor]
        d[15]=cost/max(counts2[p2[anchor]],1)
        removes.append(np.asarray(source,dtype=np.int64));anchors.append(anchor);targets.append(target)
        levels.append(level);descriptors.append(d)
    for i in take(np.flatnonzero(~boundary)):
        append(np.array([i]),i,coords[i],0)
    for level,mapping in [(1,p1),(2,p2)]:
        order=np.argsort(mapping,kind='stable');counts=np.bincount(mapping);ends=np.cumsum(counts);starts=ends-counts
        safe=np.ones(len(counts),dtype=bool);safe[mapping[boundary]]=False
        for group in take(np.flatnonzero(safe & (counts<=cap))):
            rows=order[starts[group]:ends[group]]
            append(rows,int(rows[0]),coords[rows[0]],level)
    # Empty axial neighbors only: integer displacement <=1; no hidden Adjust.
    offsets=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]])
    possibilities={};source=take(np.arange(n))
    possible=(coords[source,None,:]+offsets).reshape(-1,3)
    valid=(support['occupied'].find(possible)<0)&(possible>=lower).all(1)&(possible<=upper).all(1)
    for anchor,group,ok in zip(source,possible.reshape(-1,6,3),valid.reshape(-1,6)):
        for target in group[ok]:
            key=tuple(target)
            possibilities.setdefault(key,int(anchor))
    keys=list(possibilities)
    for index in take(np.arange(len(keys))):
        target=np.array(keys[index]);append([],possibilities[keys[index]],target,0)
    if not descriptors:
        desc=torch.empty(0,16)
    else:desc=torch.tensor(np.stack(descriptors))
    prune_incidence={};add_incidence={}
    for i,(rows,anchor)in enumerate(zip(removes,anchors)):
        if len(rows):
            for row in rows:prune_incidence.setdefault(int(row),[]).append(i)
        else:add_incidence.setdefault(int(anchor),[]).append(i)
    return ActionMenu(tuple(removes),np.asarray(anchors,dtype=np.int64),np.asarray(targets,dtype=np.int64).reshape(-1,3),
        np.asarray(levels,dtype=np.int64),np.asarray([len(r)if len(r)else 1 for r in removes],dtype=np.int64),
        desc,prune_incidence,add_incidence,cap)


def amount_choices(cap,mode='fractional'):
    if mode not in ('fractional','multiscale'):raise ValueError('Unknown Amount discretization')
    values=[0]+[max(1,int(cap*f))for f in (.05,.1,.2,.35,.5,.75,1.)]if cap else[0]
    if mode=='multiscale':
        # Generic integer resolution from one voxel to the existing cap. No
        # rate target, dataset-specific ratio, forced edits or Keep exclusion.
        value=1
        while value<=cap:values.append(value);value*=2
    return sorted(set(values))

def build_context_menu(hierarchy,context,support,ratio=.006,limit=512,seed=0):
    """Cover Native p strata; never rank Actual gain or cache learned features.

    Action descriptor[14], otherwise unused by uniform proposals, carries the
    before-edit coded-cell occupied probability (-1 if unobserved). Budget
    tokens still use their separate role flag and Keep indicator. New-mode
    checkpoints preserve this feature convention via their menu-mode setting.
    """
    if context is None or 2 not in context.observations:raise ValueError('Exact current GT Native X2 observations required')
    if not torch.equal(context.source_coordinates.cpu(),hierarchy.levels[0].coordinates.cpu()):
        raise ValueError('Context proposals require this exact canonical GT observation')
    base=build_menu(hierarchy,ratio,limit,seed,support)
    c,p,y=context.observations[2];c=c[:,1:].cpu().numpy();p=p.cpu().numpy();y=y.cpu().numpy()
    native=RowIndex(c);xyz=support['coords'];rng=np.random.RandomState(seed)
    def probabilities(target):
        index=native.find(target);known=index>=0
        values=np.full(len(index),np.nan);values[known]=p[index[known]]
        return values
    def balanced(indices,values):
        groups=[]
        bins=np.digitize(values,[.1,.5,.9]);per=(limit+3)//4
        for b in range(4):
            group=indices[bins==b];rng.shuffle(group);groups.extend(group[:per].tolist())
        return np.array(groups[:limit],dtype=np.int64)
    lower=xyz.min(0);upper=xyz.max(0);boundary=((xyz==lower)|(xyz==upper)).any(1)
    p1=support['p1'];p2=support['p2'];counts=support['counts2']
    safe=np.ones(len(counts),dtype=bool);safe[p2[boundary]]=False
    parents=hierarchy.levels[2].coordinates[:,1:].cpu().numpy()
    eligible=np.flatnonzero(safe & (counts<=base.maximum_charge));values=probabilities(parents[eligible]);eligible=eligible[np.isfinite(values)]
    selected=balanced(eligible,probabilities(parents[eligible]))
    order=np.argsort(p2,kind='stable');ends=np.cumsum(counts);starts=ends-counts
    # Retain unchanged single/X1 families; replace X2 and Add proposals only.
    keep=[i for i,(r,l)in enumerate(zip(base.removes,base.levels))if len(r)and l<2]
    removes=[base.removes[i]for i in keep];anchors=base.anchors[keep].tolist()
    targets=list(base.targets[keep]);levels=base.levels[keep].tolist();desc=[base.descriptors[i].numpy().copy()for i in keep]
    for parent in selected:
        rows=order[starts[parent]:ends[parent]];anchor=int(rows[0]);d=np.zeros(16,dtype=np.float32)
        d[2]=1;d[3:10]=[1,len(rows)/64,-len(rows)/64,-len(np.unique(p1[rows]))/8,-1,support['counts1'][p1[anchor]]/8,counts[parent]/64]
        d[15]=len(rows)/counts[parent]
        d[14]=probabilities(parents[parent:parent+1])[0]
        removes.append(rows);anchors.append(anchor);targets.append(xyz[anchor]);levels.append(2);desc.append(d)
    # Larger neutral anchor draw exposes rare empty coded cells. Bounded arrays,
    # no dense occupancy volume, no per-candidate codec calls.
    source=rng.choice(len(xyz),min(len(xyz),16384),replace=False)
    offsets=np.array([[-1,0,0],[1,0,0],[0,-1,0],[0,1,0],[0,0,-1],[0,0,1]])
    target=(xyz[source,None,:]+offsets).reshape(-1,3);anchor=np.repeat(source,6)
    valid=(support['occupied'].find(target)<0)&(target>=lower).all(1)&(target<=upper).all(1)
    target=target[valid];anchor=anchor[valid]
    _,first=np.unique(target,axis=0,return_index=True);target=target[first];anchor=anchor[first]
    coded_new=support['parent2'].find(target//4)<0;values=probabilities(target//4)
    # Each coverage group gets capacity; fine SR-count-only edits remain too.
    groups=[np.flatnonzero(~coded_new)]
    for lo,hi in [(0,.1),(.1,.5),(.5,.9),(.9,1.01)]:
        groups.append(np.flatnonzero(coded_new & np.isfinite(values) & (values>=lo)&(values<hi)))
    chosen=[];per=(limit+len(groups)-1)//len(groups)
    for group in groups:rng.shuffle(group);chosen.extend(group[:per].tolist())
    for i in chosen[:limit]:
        a=int(anchor[i]);t=target[i];d=np.zeros(16,dtype=np.float32);d[1]=1
        d[3:10]=[0,1/64,1/64,int(support['parent1'].find((t//2)[None])[0]<0)/8,int(coded_new[i]),support['counts1'][p1[a]]/8,counts[p2[a]]/64]
        d[10:13]=t-xyz[a];d[15]=1/max(counts[p2[a]],1)
        d[14]=values[i]if np.isfinite(values[i])else -1.
        removes.append(np.empty(0,dtype=np.int64));anchors.append(a);targets.append(t);levels.append(0);desc.append(d)
    prune_incidence={};add_incidence={}
    for i,(rows,anchor)in enumerate(zip(removes,anchors)):
        for row in rows:prune_incidence.setdefault(int(row),[]).append(i)
        if not len(rows):add_incidence.setdefault(int(anchor),[]).append(i)
    # Existing fine Prune proposals also get their observed coded-cell p.
    for i in range(len(keep)):
        value=probabilities((np.asarray(targets[i])//4)[None])[0]
        desc[i][14]=value if np.isfinite(value)else -1.
    return ActionMenu(tuple(removes),np.array(anchors,dtype=np.int64),np.array(targets,dtype=np.int64),
        np.array(levels,dtype=np.int64),np.array([len(r)if len(r)else 1 for r in removes],dtype=np.int64),
        torch.tensor(np.stack(desc)),prune_incidence,add_incidence,base.maximum_charge)


def sample_legal_plan(budget_logits,action_logits,menu,generator,greedy=False,amount_mode='fractional'):
    """Exact log π(budget|X)+sum log π(action|legal history,budget,X).

    No resampling of rejected sampled actions; illegal actions have probability
    zero BEFORE sampling. The independent menu draw is an ancillary variable.
    """
    choices=amount_choices(menu.maximum_charge,amount_mode)
    bl=budget_logits.to(device='cpu',dtype=torch.float64)
    def choose(logits):
        lp=torch.log_softmax(logits,0)
        i=int(lp.argmax())if greedy else int(torch.multinomial(lp.detach().exp(),1,generator=generator))
        return i,lp[i]
    b,log_prob=choose(bl);budget=choices[b];remaining=budget
    al=action_logits(budget)if callable(action_logits)else action_logits
    al=al.to(device='cpu',dtype=torch.float64)
    available=np.ones(len(menu.costs),dtype=bool);selected=[]
    while remaining>0:
        legal=available & (menu.costs<=remaining)
        indices=np.flatnonzero(legal)
        if not len(indices):break
        where,term=choose(al[torch.tensor(indices)])
        chosen=int(indices[where]);selected.append(chosen);log_prob=log_prob+term
        remaining-=int(menu.costs[chosen]);available[chosen]=False
        rows=menu.removes[chosen]
        if len(rows):
            for row in rows:
                available[menu.prune_incidence.get(int(row),[])]=False
                available[menu.add_incidence.get(int(row),[])]=False
        else:
            anchor=int(menu.anchors[chosen])
            available[menu.prune_incidence.get(anchor,[])]=False
            available[menu.add_incidence.get(anchor,[])]=False
    return dict(selected=selected,log_probability=log_prob,requested_budget=budget,realized_charge=budget-remaining,
                exhausted=remaining>0,budget_probabilities=torch.softmax(bl.detach(),0).tolist(),
                amount_choices=choices,menu_candidates=len(menu.costs))


def execute_plan(coordinates,menu,action):
    """Reuse existing builder as a validator, never as policy candidate ranking.

    Only sampled sources/directions have finite scores. Require ALL sampled
    edits to survive synthesis; a rejection is an error, not an ignored action.
    """
    xyz=coordinates[:,1:].cpu().long();chosen=action['selected']
    removed=sorted({int(r)for i in chosen for r in menu.removes[i]})
    add_indices=[i for i in chosen if not len(menu.removes[i])]
    anchors=[int(menu.anchors[i])for i in add_indices]
    sources=sorted(set(removed+anchors))or[0];local={s:i for i,s in enumerate(sources)}
    scores=torch.full((1,1,3,len(sources)),-torch.inf)
    for rank,row in enumerate(removed):scores[0,0,PRUNE,local[row]]=float(len(removed)-rank)
    for rank,row in enumerate(anchors):scores[0,0,ADD,local[row]]=float(len(anchors)-rank)
    builder=ExecutableVoxelPlanBuilder();direction_by_source={}
    for i in add_indices:
        row=int(menu.anchors[i]);offset=torch.tensor(menu.targets[i])-xyz[row]
        slot=torch.nonzero((builder.neighbor_offsets==offset).all(1),as_tuple=False).flatten()
        if len(slot)!=1:raise ValueError('Illegal Add displacement')
        direction_by_source[row]=int(slot[0])
    def direction_provider(batch,slot,op,indices):
        values=torch.full((len(indices),26),-torch.inf)
        for i,row in enumerate(indices.tolist()):
            if row in direction_by_source:values[i,direction_by_source[row]]=0.
        return values
    plan=builder.build(xyz.T[None],scores,torch.tensor([[[len(removed),len(anchors),0]]]),
        torch.tensor([[[PRUNE,ADD,ADJUST]]]),direction_logit_provider=direction_provider,
        source_indices=torch.tensor([sources]),target_coord_min=xyz.amin(0),target_coord_max=xyz.amax(0),
        operation_enabled=torch.tensor([[[True,True,False]]]),assume_unique_coords=True)
    if plan.accepted_count[0,0].tolist()!=[len(removed),len(anchors),0]:
        raise RuntimeError('Sampled legal plan rejected by existing execution contract')
    edited,valid=apply_selected_executable_plan(xyz.T[None],plan,torch.tensor([0]))
    result=edited[0,:,valid[0]].T.long()
    if len(result)!=len(xyz)-len(removed)+len(anchors)or len(torch.unique(result,dim=0))!=len(result):
        raise RuntimeError('Final occupancy/count mismatch')
    family_usage={}
    for kind,name in enumerate(('single_prune','X1_prune','X2_prune','axial_add')):
        ids=[i for i,(r,l)in enumerate(zip(menu.removes,menu.levels))if(3 if not len(r)else int(l))==kind]
        family_set=set(ids);selected=[i for i in chosen if i in family_set]
        family_usage[name]=dict(menu_events=len(ids),selected_events=len(selected),
                               selected_voxel_charge=int(menu.costs[selected].sum()))
    return result,dict(Add=len(anchors),Prune=len(removed),Adjust=0,requested_budget=action['requested_budget'],
        realized_charge=len(removed)+len(anchors),selected_events=len(chosen),menu_candidates=action['menu_candidates'],
        source_indices=removed,add_coordinates=[menu.targets[i].tolist()for i in add_indices],rejected_sampled_edits=0,
        family_usage=family_usage)
