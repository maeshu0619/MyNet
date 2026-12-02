"""Route5専用のX2候補と疎な編集中状態。旧経路には接続しない。"""
from dataclasses import dataclass
import numpy as np
import torch

from .autonomous_context_arrays import RowIndex
from .route5_actions import ActionMenu,prepare_support,execute_plan


def slots(x):return (x[:,0]%2)*4+(x[:,1]%2)*2+x[:,2]%2


def prepare_universe(hierarchy,context):
    support=prepare_support(hierarchy);xyz=support['coords'];lower=xyz.min(0);upper=xyz.max(0)
    boundary=((xyz==lower)|(xyz==upper)).any(1);order=np.argsort(support['p2'],kind='stable')
    ends=np.cumsum(support['counts2']);starts=ends-support['counts2']
    safe=np.ones(len(ends),dtype=bool);safe[support['p2'][boundary]]=False
    c,p,y=context.observations[2];lookup=RowIndex(c[:,1:].numpy());prob=p.numpy()
    p3=RowIndex(hierarchy.levels[3].coordinates[:,1:].numpy())
    targets=[];anchors=[]
    # X2境界を跨ぐ6近傍だけ調べる。固定GTの結果を再利用し、学習特徴は保存しない。
    for axis in range(3):
        for direction in (-1,1):
            source=np.flatnonzero(xyz[:,axis]%4==(0 if direction<0 else 3))
            t=xyz[source].copy();t[:,axis]+=direction
            good=(t>=lower).all(1)&(t<=upper).all(1)&(support['parent2'].find(t//4)<0)&(p3.find(t//8)>=0)
            targets.append(t[good]);anchors.append(source[good])
    target=np.concatenate(targets);anchor=np.concatenate(anchors)
    cell,inv=np.unique(target//4,axis=0,return_inverse=True);sort=np.argsort(inv,kind='stable')
    counts=np.bincount(inv);ae=np.cumsum(counts);ast=ae-counts;native=lookup.find(cell)
    if (native<0).any():raise ValueError('既存X3内の空X2にNative観測がない')
    maps=[None]+[{tuple(c):int(m)for c,m in zip(level.coordinates[:,1:].numpy(),level.child_mask.numpy())}for level in hierarchy.levels[1:]]
    occupied=hierarchy.levels[2].coordinates[:,1:].numpy();pi=lookup.find(occupied)
    return dict(support=support,xyz=xyz,lower=lower,upper=upper,boundary=boundary,safe_cells=np.flatnonzero(safe),
        prune_rows=tuple(order[a:b]for a,b in zip(starts,ends)),prune_cells=occupied,prune_probability=prob[pi],
        add_cells=cell,add_probability=prob[native],witness_targets=target[sort],witness_anchors=anchor[sort],
        witness_starts=ast,witness_ends=ae,base_masks=maps)


@dataclass
class EditEvent:
    op: int                         # 1:Add、0:Prune
    rows: np.ndarray
    anchors: np.ndarray
    targets: np.ndarray
    cells: np.ndarray
    coarse: bool
    probability: float
    bundle_size: int = 1
    @property
    def cost(self):return len(self.targets)if self.op else len(self.rows)


def stratified(indices,probability,count,rng):
    # 確率帯を被覆するだけで良否の順位を付けない。
    count=min(len(indices),int(count));groups=[]
    bins=np.digitize(probability[indices],[.1,.5,.9])
    for b in range(4):
        g=indices[bins==b].copy();rng.shuffle(g);groups.append(list(g))
    chosen=[]
    while len(chosen)<count:
        progress=False
        for g in groups:
            if g and len(chosen)<count:chosen.append(g.pop());progress=True
        if not progress:break
    return chosen


def candidates(universe,add_quota,prune_quota,seed):
    u=universe;s=u['support'];xyz=u['xyz'];rng=np.random.RandomState(seed);events=[]
    if add_quota:
        count=min(len(u['add_cells']),max(128,2*add_quota))
        ids=stratified(np.arange(len(u['add_cells'])),u['add_probability'],count,rng)
        used=set();singles=[]
        for cell_id in ids:
            a,b=u['witness_starts'][cell_id],u['witness_ends'][cell_id]
            options=np.arange(a,b);rng.shuffle(options)
            valid=[i for i in options if int(u['witness_anchors'][i])not in used]
            if not valid:continue
            i=valid[0];anchor=int(u['witness_anchors'][i]);used.add(anchor)
            e=EditEvent(1,np.empty(0,dtype=np.int64),np.array([anchor]),u['witness_targets'][i:i+1],u['add_cells'][cell_id:cell_id+1],True,float(u['add_probability'][cell_id]))
            singles.append(e)
        events+=singles
        # 同じX4内の小bundle。単点候補も残し、実X0個数を課金する。
        groups={}
        for e in singles:groups.setdefault(tuple(e.cells[0]//4),[]).append(e)
        for group in groups.values():
            rng.shuffle(group)
            for start in range(0,len(group)-1,8):
                part=group[start:start+8]
                if len(part)>1:
                    for e in part:e.bundle_size=len(part)
                    events.append(EditEvent(1,np.empty(0,dtype=np.int64),np.concatenate([e.anchors for e in part]),
                    np.concatenate([e.targets for e in part]),np.concatenate([e.cells for e in part]),True,float(np.mean([e.probability for e in part]))))
        # SR数調整用は少数。符号化格子を増やす候補と区別する。
        sr_count=0
        for anchor in rng.choice(len(xyz),min(len(xyz),256),replace=False):
            for axis,d in [(0,1),(0,-1),(1,1),(1,-1),(2,1),(2,-1)]:
                t=xyz[anchor].copy();t[axis]+=d
                if (t<u['lower']).any()or(t>u['upper']).any():continue
                cell=int(s['parent2'].find((t//4)[None])[0])
                if s['occupied'].find(t[None])[0]>=0 or cell<0:continue
                events.append(EditEvent(1,np.empty(0,dtype=np.int64),np.array([anchor]),t[None],(t//4)[None],False,float(u['prune_probability'][cell])));sr_count+=1;break
            if sr_count>=32:break
    if prune_quota:
        cost=u['support']['counts2'];eligible=u['safe_cells'][cost[u['safe_cells']]<=prune_quota]
        count=max(128,min(len(eligible),2*prune_quota))
        for i in stratified(eligible,u['prune_probability'],count,rng):
            rows=u['prune_rows'][i]
            events.append(EditEvent(0,rows,np.array([rows[0]]),np.empty((0,3),dtype=np.int64),u['prune_cells'][i:i+1],True,float(u['prune_probability'][i])))
        for row in rng.choice(np.flatnonzero(~u['boundary']),min(128,int((~u['boundary']).sum())),replace=False):
            cell=s['p2'][row];events.append(EditEvent(0,np.array([row]),np.array([row]),np.empty((0,3),dtype=np.int64),xyz[row:row+1]//4,False,float(u['prune_probability'][cell])))
    return events


class SparseEditState:
    def __init__(self,u):
        self.u=u;self.overlay=[{}for _ in range(5)];self.touched={};self.touched4={};self.removed=set();self.added=set();self.add_anchors=set();self.changed_cells=set()
    def mask(self,level,coord):return self.overlay[level].get(tuple(coord),self.u['base_masks'][level].get(tuple(coord),0))
    def update_point(self,point,add):
        point=np.array(point,dtype=np.int64)
        for level in range(1,5):
            parent=point//2;bit=1<<int(slots(point[None])[0]);old=self.mask(level,parent)
            new=(old|bit)if add else(old & ~bit);self.overlay[level][tuple(parent)]=new
            if bool(old)==bool(new):break
            point=parent
    def descriptor(self,e,budget,cap,remaining,share):
        u=self.u;xyz=u['xyz'];d=np.zeros(16,dtype=np.float32);d[1 if e.op else 2]=1;d[3]=.5 if e.coarse else 0;d[4]=e.cost/64
        if e.op:
            delta1=sum(self.mask(1,p//2)==0 for p in e.targets);delta2=sum(self.mask(2,c)==0 for c in e.cells)
        else:
            groups={}
            for p in xyz[e.rows]:groups.setdefault(tuple(p//2),0);groups[tuple(p//2)]|=1<<int(slots(p[None])[0])
            empty=[np.array(c)for c,m in groups.items()if(self.mask(1,c)&~m)==0]
            changes={}
            for c in empty:changes.setdefault(tuple(c//2),0);changes[tuple(c//2)]|=1<<int(slots(c[None])[0])
            delta1=-len(empty);delta2=-sum((self.mask(2,c)&~m)==0 for c,m in changes.items())
        d[5:8]=[(e.cost if e.op else-e.cost)/64,delta1/8,delta2]
        d[8]=np.mean([self.mask(2,c).bit_count()if hasattr(int,'bit_count')else bin(self.mask(2,c)).count('1')for c in e.cells])/8
        parents={tuple(c//2)for c in e.cells};ancestors={tuple(c//4)for c in e.cells}
        d[9]=np.mean([bin(self.mask(4,c)).count('1')/8 for c in ancestors]);d[10]=np.mean([self.mask(3,c)/255 for c in parents])
        d[11]=sum(self.touched4.get(c,0)for c in ancestors)/16;d[12]=remaining/max(budget,1);d[13]=np.log1p(budget)/np.log1p(max(cap,1));d[14]=e.probability;d[15]=share
        return d
    def legal(self,e):
        if e.op:
            if any(int(a)in self.removed or int(a)in self.add_anchors for a in e.anchors):return False
            if any(tuple(t)in self.added for t in e.targets):return False
            if not e.coarse and any(self.mask(2,c)==0 for c in e.cells):return False
        else:
            if any(int(r)in self.removed or int(r)in self.add_anchors for r in e.rows):return False
            if e.coarse and any(tuple(c)in self.changed_cells for c in e.cells):return False
        return True
    def apply(self,e):
        if e.op:
            for a,p in zip(e.anchors,e.targets):self.add_anchors.add(int(a));self.added.add(tuple(p));self.update_point(p,True)
            if not e.coarse:self.changed_cells.update(map(tuple,e.cells))
        else:
            for r in e.rows:self.removed.add(int(r));self.update_point(self.u['xyz'][r],False)
        parents={tuple(c//2)for c in e.cells}
        for p in parents:self.touched[p]=self.touched.get(p,0)+1
        ancestors={tuple(c//4)for c in e.cells}
        for p in ancestors:self.touched4[p]=self.touched4.get(p,0)+1
        return {(3,p)for p in parents}|{(4,p)for p in ancestors}


def synthesize(u,events,selected,budget):
    # 既存合成器へ選択済みの原子的Add/Pruneだけ渡す。順位による再選択はしない。
    removes=[];anchors=[];targets=[];levels=[]
    for i in selected:
        e=events[i]
        if e.op:
            for a,t in zip(e.anchors,e.targets):removes.append(np.empty(0,dtype=np.int64));anchors.append(a);targets.append(t);levels.append(0)
        else:removes.append(e.rows);anchors.append(e.rows[0]);targets.append(u['xyz'][e.rows[0]]);levels.append(2 if e.coarse else 0)
    if not removes:
        menu=ActionMenu((),np.empty(0,dtype=np.int64),np.empty((0,3),dtype=np.int64),np.empty(0,dtype=np.int64),np.empty(0,dtype=np.int64),torch.empty(0,16),{},{},budget)
    else:
        menu=ActionMenu(tuple(removes),np.array(anchors),np.array(targets),np.array(levels),np.array([len(r)if len(r)else 1 for r in removes]),torch.zeros(len(removes),16),{},{},budget)
    action=dict(selected=list(range(len(removes))),requested_budget=budget,menu_candidates=len(events))
    coords=torch.cat((torch.zeros(len(u['xyz']),1,dtype=torch.long),torch.tensor(u['xyz'])),1)
    return execute_plan(coords,menu,action)
