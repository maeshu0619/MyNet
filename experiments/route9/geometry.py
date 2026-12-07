"""整数占有集合を一度索引化し、選ばれた位置の少数の合法編集だけを実体化する。"""
from collections import Counter
import numpy as np
from scipy.spatial import cKDTree
from experiments.route8.selfplay.actions import SLOTS,canonical,FAMILIES
from models.route7.features import action_features
from models.route8.features import context_extra,encode_extra


class SparseState:
    def __init__(self,env,budget):
        self.env=env;self.x=np.asarray(env.points,np.int64);self.budget=budget
        if getattr(env,'fast_index',False):
            from .array_ops import unique_rows
            unique=unique_rows
        else:unique=np.unique
        self.n0,self.n1,self.n2=env.inp['n0'],env.inp['n1'],env.inp['n2']
        self.cells,self.inv,self.size=unique(self.x//4,axis=0,return_inverse=True,return_counts=True)
        self.occupied=set(map(tuple,self.cells));self.cell_count=dict(zip(map(tuple,self.cells),map(int,self.size)))
        self.order=np.argsort(self.inv,kind='stable');self.offset=np.r_[0,np.cumsum(self.size)]
        self.lower=self.x.min(0);self.upper=self.x.max(0);self.extent=np.maximum(np.ptp(self.cells,0),1);self.cell_min=self.cells.min(0)
        self.parent,self.pc=unique(self.x//2,axis=0,return_counts=True)
        self.parents=dict(zip(map(tuple,self.parent),map(int,self.pc)))
        boundary=np.column_stack([self.x[:,j]==edge[j] for j in range(3) for edge in (self.lower,self.upper)])
        self.boundary_totals=boundary.sum(0);bc=np.zeros((len(self.cells),6),np.int64)
        np.add.at(bc,self.inv,boundary.astype(np.int64))
        self.safe_cell=np.all(bc<self.boundary_totals,axis=1)&(self.size<=budget)&(self.size<self.n0)
        self.essential=np.any(boundary&(self.boundary_totals==1),axis=1)
        fine_safe=np.bincount(self.inv,weights=(~self.essential).astype(int),minlength=len(self.cells))>0
        capacity=np.prod(np.maximum(0,np.minimum(self.cells*4+3,self.upper)-np.maximum(self.cells*4,self.lower)+1),axis=1)
        parents=unique(self.cells//2,axis=0);empty=(parents[:,None,:]*2+SLOTS).reshape(-1,3)
        good=np.array([tuple(v) not in self.occupied for v in empty])
        good &= np.all(empty*4<=self.upper,1)&np.all(empty*4+3>=self.lower,1)
        self.empty=empty[good];self.empty_set=set(map(tuple,self.empty));self.destinations={}
        group_min=np.full_like(self.cells,np.iinfo(np.int64).max);group_max=np.full_like(self.cells,np.iinfo(np.int64).min)
        np.minimum.at(group_min,self.inv,self.x);np.maximum.at(group_max,self.inv,self.x)
        sw=[];eligible=np.flatnonzero(self.safe_cell&(2*self.size<=budget))
        # 各セルの8兄弟を小さなchunkで検査する。候補順と合法条件は逐次版と同一。
        for start in range(0,len(eligible),4096):
            ids=eligible[start:start+4096];sources=self.cells[ids]
            targets=sources[:,None,:]//2*2+SLOTS[None,:,:];shift=(targets-sources[:,None,:])*4
            legal=np.array([tuple(d) in self.empty_set for d in targets.reshape(-1,3)]).reshape(len(ids),8)
            legal &= np.all(group_min[ids,None,:]+shift>=self.lower,axis=2)
            legal &= np.all(group_max[ids,None,:]+shift<=self.upper,axis=2)
            for j in np.flatnonzero(legal.any(1)):
                c=sources[j];self.destinations[tuple(c)]=list(targets[j,legal[j]]);sw.append(c)
        self.leaves={'Add':self.empty if budget else np.empty((0,3),int),
            'Prune':self.cells[self.safe_cell], 'Swap':np.asarray(sw,np.int64).reshape(-1,3),
            'FineAdd':self.cells[capacity>self.size] if budget else np.empty((0,3),int),
            'FinePrune':self.cells[(self.size>1)&fine_safe] if budget else np.empty((0,3),int)}
        self.indices={tuple(c):i for i,c in enumerate(self.cells)};self.nearest=None
        if getattr(env,'fast_index',False):
            from .feature_cache import context_extra as observe
        else:observe=context_extra
        self.context,self.quantiles=observe(env.inp,env.entry)

    def group(self,c):
        i=self.indices[tuple(c)];return self.x[self.order[self.offset[i]:self.offset[i+1]]]

    def row(self,family,remove=(),add=(),src=None,dst=None):
        remove=canonical(remove);add=canonical(add)
        if len(remove)+len(add)>self.budget:return None
        if len(add) and (np.any(add<self.lower) or np.any(add>self.upper)):return None
        for j in range(3):
            for k,edge in enumerate((self.lower[j],self.upper[j])):
                if np.sum(remove[:,j]==edge)>=self.boundary_totals[2*j+k] and not np.any(add[:,j]==edge):return None
        n0=self.n0+len(add)-len(remove)
        if n0<=0:return None
        delta=Counter(map(tuple,add//2));delta.subtract(map(tuple,remove//2))
        n1=self.n1+sum(int(self.parents.get(c,0)+v>0)-int(self.parents.get(c,0)>0) for c,v in delta.items())
        dc=Counter(map(tuple,add//4));dc.subtract(map(tuple,remove//4))
        activated=[c for c,d in dc.items() if not self.cell_count.get(c,0) and d>0]
        removed=[c for c,d in dc.items() if self.cell_count.get(c,0)>0 and self.cell_count[c]+d==0]
        return dict(kind='Count',family=family,n0=n0,n1=n1,ratio0=n0/self.n0,ratio1=n1/self.n1,
            remove=remove.tolist(),add=add.tolist(),src=np.asarray(src).tolist(),dst=np.asarray(dst if dst is not None else src).tolist(),
            delta2=len(activated)-len(removed),activated=activated,removed=removed,cost=len(add)+len(remove))

    def representative(self,c):
        if self.nearest is None:self.nearest=cKDTree(self.x)
        p=self.x[int(self.nearest.query(c*4+1.5)[1])]
        return np.minimum(np.maximum(np.minimum(np.maximum(p,c*4),c*4+3),self.lower),self.upper)

    def templates(self,family,c,scopes):
        rows=[];c=np.asarray(c,np.int64)
        if family in ('Add','Prune'):
            leaves=self.leaves[family]
            distance=((leaves-c)**2).sum(1);order=np.lexsort((leaves[:,2],leaves[:,1],leaves[:,0],distance))
            for amount in scopes:
                selected=leaves[order[:min(amount,len(leaves))]]
                if family=='Add':a=np.asarray([self.representative(v) for v in selected]);b=[]
                else:b=np.concatenate([self.group(v) for v in selected]);a=[]
                row=self.row(family,b,a,c)
                if row:row['scope']=len(selected);rows.append(row)
        elif family=='Swap':
            g=self.group(c)
            for dst in self.destinations.get(tuple(c),[]):
                row=self.row(family,g,g+(dst-c)*4,c,dst)
                if row:row['scope']=1;rows.append(row)
        else:
            g=self.group(c)
            if family=='FineAdd':
                have=set(map(tuple,g));all_points=c*4+np.array(list(np.ndindex(4,4,4)))
                valid=np.all(all_points>=self.lower,1)&np.all(all_points<=self.upper,1)
                missing=np.asarray([p for p in all_points[valid] if tuple(p) not in have],np.int64).reshape(-1,3)
                flag=np.array([tuple(p//2) in self.parents for p in missing])
                variants=[np.r_[np.where(flag)[0],np.where(~flag)[0]],np.r_[np.where(~flag)[0],np.where(flag)[0]]]
                for order in variants:
                    for k in (1,4,16):
                        if len(order):
                            row=self.row(family,[],missing[order[:k]],c)
                            if row:rows.append(row)
            else:
                ids=self.order[self.offset[self.indices[tuple(c)]]:self.offset[self.indices[tuple(c)]+1]]
                eligible=self.x[ids[~self.essential[ids]]]
                # 同じX1を残す並びと、X1親を消す並びを別の合法Amountとして扱う。
                psize=np.array([self.parents[tuple(p//2)] for p in eligible])
                for order in (np.argsort(psize,kind='stable'),np.argsort(-psize,kind='stable')):
                    for k in (1,4,16):
                        if len(order):
                            take=eligible[order[:min(k,len(g)-1)]]
                            row=self.row(family,take,[],c)
                            if row:rows.append(row)
        unique={}
        for r in rows:
            key=(tuple(map(tuple,r['remove'])),tuple(map(tuple,r['add'])))
            if key not in unique:unique[key]=r
        return list(unique.values())

    def count_rows(self):
        rows=[];seen=set();inp=self.env.inp
        offsets=(.0025,.005,.01,.02,.04,.06)
        for d0,d1 in [(v,0) for v in offsets+tuple(-v for v in offsets)]+[(0,v) for v in offsets+tuple(-v for v in offsets)]+[(v,v) for v in (-.04,-.01,.01,.04)]:
            a,b=round(self.n0*(1+d0)),round(self.n1*(1+d1))
            base=self.env.initial
            if (a,b) in seen or (a,b)==(self.n0,self.n1):continue
            if not self.n2<=b<=8*self.n2 or not b<=a<=8*b:continue
            if not .8<=a/base['n0']<=1.25 or not .8<=b/base['n1']<=1.25:continue
            seen.add((a,b));rows.append(dict(kind='Count',family='Count',n0=a,n1=b,ratio0=a/self.n0,ratio1=b/self.n1))
        return rows

    def tensors(self,rows,role,remaining,descriptors=None):
        s=np.zeros((len(rows),41),np.float32);d=np.zeros((len(rows),12),np.float32)
        d[:,role]=1;d[:,3]=remaining
        for i,a in enumerate(rows):
            s[i,FAMILIES.index(a['family'])]=1
            if 'src' in a:
                src=np.asarray(a['src']);dst=np.asarray(a['dst']);neighbors=src//2*2+SLOTS
                before=np.array([tuple(p) in self.occupied for p in neighbors],np.float32);after=before.copy()
                gone=set(map(tuple,a.get('removed',[])));new=set(map(tuple,a.get('activated',[])))
                for j,p in enumerate(neighbors):
                    if tuple(p) in gone:after[j]=0
                    if tuple(p) in new:after[j]=1
                s[i,9:17]=before;s[i,17:25]=after
                s[i,25:29]=[(a['n0']-self.n0)/self.n0,a['ratio1']-1,a.get('delta2',0)/self.n2,float(not np.array_equal(src//2,dst//2))]
                s[i,29:32]=(src-self.cell_min)/self.extent;s[i,32:35]=(dst-self.cell_min)/self.extent
                s[i,35:37]=[self.env.native.get(tuple(src),.5),self.env.native.get(tuple(dst),.5)]
                for j,c in enumerate((src,dst)):
                    s[i,37+2*j]=sum(tuple(c+v) in self.occupied for v in np.r_[np.eye(3,dtype=np.int64),-np.eye(3,dtype=np.int64)])/6
                    s[i,38+2*j]=sum(tuple(c+np.array(v)-1) in self.occupied for v in np.ndindex(3,3,3) if v!=(1,1,1))/26
                d[i,6]=a.get('delta2',0)/self.n2;d[i,8]=a.get('cost',0)/max(self.budget,1)
                d[i,9]=s[i,35];d[i,10]=s[i,36]
                d[i,11]=np.log1p(a.get('scope',1))/np.log(65)
            if descriptors is not None:d[i,4:8]=descriptors[i]
        import torch
        return tuple(torch.from_numpy(v) for v in (self.env.inp['context'],action_features(rows),encode_extra(self.context,self.quantiles,rows),s,d))

    def descriptor(self,family,c):
        return dict(kind='Count',family=family,n0=self.n0,n1=self.n1,ratio0=1.,ratio1=1.,src=list(c),dst=list(c))
