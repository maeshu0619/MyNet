"""X2構造Bundleの局所候補。構造による候補被覆とActualによる良否を区別する。"""
from dataclasses import dataclass
import copy
import numpy as np
from scipy.spatial import cKDTree

from .route5_x2_actions import EditEvent,SparseEditState


@dataclass
class StructuralBundle:
    atoms: list
    family: str
    descriptor: np.ndarray
    anchors: np.ndarray
    add: int
    prune: int
    native_band: bool=False


class BundleCatalogue:
    """学習値を含まないGT親子対応。従来の固定GT cacheから安全に再生成できる。"""
    def __init__(self,universe):
        self.u=universe
        self.parents=np.unique(universe['xyz']//8,axis=0)
        self.tree=cKDTree(self.parents)
        self.add={};self.prune={};self.sr={}
        for i,c in enumerate(universe['add_cells']):self.add.setdefault(tuple(c//2),[]).append(i)
        for i in universe['safe_cells']:
            self.prune.setdefault(tuple(universe['prune_cells'][i]//2),[]).append(int(i))
        parent_index={tuple(c):i for i,c in enumerate(self.parents)}
        self.bands={};self.band_centers={}
        for name,coordinates,probability in [('add',universe['add_cells'],universe['add_probability']),('prune',universe['prune_cells'],universe['prune_probability'])]:
            bands=np.digitize(probability,np.quantile(probability,[.25,.5,.75]))if len(probability)else np.empty(0,dtype=int)
            self.bands[name]=bands
            self.band_centers[name]={b:np.array(sorted({parent_index[tuple(c//2)]for c in coordinates[bands==b]}),dtype=np.int64)for b in range(4)}
        rng=np.random.RandomState(713)
        rows=rng.choice(len(universe['xyz']),min(65536,len(universe['xyz'])),replace=False)
        xyz=universe['xyz'];support=universe['support'];offsets=np.array([(1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)])
        rng.shuffle(offsets);targets={};remaining=rows.copy()
        for offset in offsets:
            t=xyz[remaining]+offset
            good=(t>=universe['lower']).all(1)&(t<=universe['upper']).all(1)
            good&=support['occupied'].find(t)<0
            good&=support['parent2'].find(t//4)>=0
            for r,p in zip(remaining[good],t[good]):targets[int(r)]=p
            remaining=remaining[~good]
        for row in rows:
            row=int(row);self.sr.setdefault(tuple(xyz[row]//8),[]).append(row)
        self.sr_targets=targets

    def add_atom(self,i,rng):
        u=self.u;j=rng.randint(u['witness_starts'][i],u['witness_ends'][i]);anchor=int(u['witness_anchors'][j])
        return EditEvent(1,np.empty(0,dtype=np.int64),np.array([anchor]),u['witness_targets'][j:j+1],u['add_cells'][i:i+1],True,float(u['add_probability'][i]))

    def prune_atom(self,i):
        u=self.u;rows=u['prune_rows'][i]
        return EditEvent(0,rows,np.array([rows[0]]),np.empty((0,3),dtype=np.int64),u['prune_cells'][i:i+1],True,float(u['prune_probability'][i]))


def clone_state(state):
    result=copy.copy(state)
    for name in ('overlay',):setattr(result,name,[dict(x)for x in getattr(state,name)])
    for name in ('touched','touched4'):setattr(result,name,dict(getattr(state,name)))
    for name in ('removed','added','add_anchors','changed_cells'):setattr(result,name,set(getattr(state,name)))
    return result


def build_bundle(catalogue,state,add,prune,center,family,rng,budget,cap,remaining,share,native_band=False):
    """近い親領域から合法な同予算候補を作る。Native確率で採択順位を付けない。"""
    u=catalogue.u;trial=clone_state(state);atoms=[];a_left=add;p_left=prune
    count=min(len(catalogue.parents),max(32,2*(add+prune)))
    _,indices=catalogue.tree.query(catalogue.parents[center],k=count)
    parents=catalogue.parents[np.atleast_1d(indices)]
    # 近傍32親ごとに順序を乱し、形状の局所性と候補の多様性を両立する。
    for start in range(0,len(parents),32):rng.shuffle(parents[start:start+32])
    def accept(event):
        nonlocal a_left,p_left
        if event.op and(event.cost>a_left or not trial.legal(event)):return False
        if not event.op and(event.cost>p_left or not trial.legal(event)):return False
        trial.apply(event);atoms.append(event)
        if event.op:a_left-=event.cost
        else:p_left-=event.cost
        return True
    if family!='sr_count':
        for parent in parents:
            key=tuple(parent);adds=list(catalogue.add.get(key,()));prunes=list(catalogue.prune.get(key,()))
            if native_band:
                adds=[i for i in adds if catalogue.bands['add'][i]==3]
                prunes=[i for i in prunes if catalogue.bands['prune'][i]==0]
            rng.shuffle(adds);rng.shuffle(prunes)
            if family=='x3_exchange':
                for ai in adds:
                    if not a_left or not p_left:break
                    if trial.mask(2,u['add_cells'][ai])!=0:continue
                    ae=catalogue.add_atom(ai,rng)
                    if not trial.legal(ae):continue
                    for pi in prunes:
                        pe=catalogue.prune_atom(pi)
                        if pe.cost>p_left or not trial.legal(pe)or np.isin(ae.anchors,pe.rows).any():continue
                        # 同じX3で空X2を占有化し、別の占有X2を完全に消す。
                        accept(ae)
                        if not accept(pe):raise RuntimeError('交換Bundleの合法性が不整合')
                        break
            else:
                for pi in prunes if family=='x2_prune'else():
                    if not p_left:break
                    accept(catalogue.prune_atom(pi))
                for ai in adds if family=='x2_add'else():
                    if not a_left:break
                    if trial.mask(2,u['add_cells'][ai])==0:accept(catalogue.add_atom(ai,rng))
            if not a_left and not p_left:break
    # 残りはX2を維持するSR数調整。同一X2にGTを少なくとも1点残す。
    for parent in parents:
        if not a_left and not p_left:break
        rows=list(catalogue.sr.get(tuple(parent),()));rng.shuffle(rows)
        for row in rows:
            cell=int(u['support']['p2'][row]);coord=u['xyz'][row];prob=float(u['prune_probability'][cell])
            if a_left and row in catalogue.sr_targets and trial.mask(2,coord//4):
                t=catalogue.sr_targets[row]
                accept(EditEvent(1,np.empty(0,dtype=np.int64),np.array([row]),t[None],(t//4)[None],False,prob))
            if p_left and not u['boundary'][row]and trial.mask(2,coord//4):
                kept=sum(int(r)not in trial.removed for r in u['prune_rows'][cell])
                if kept>1:accept(EditEvent(0,np.array([row]),np.array([row]),np.empty((0,3),dtype=np.int64),(coord//4)[None],False,prob))
            if not a_left and not p_left:break
    if a_left or p_left:return None
    touched1=set();touched2=set();touched3=set();anchors=[];proxy=[]
    for e in atoms:
        points=e.targets if e.op else u['xyz'][e.rows]
        touched1.update(map(tuple,points//2));touched2.update(map(tuple,points//4));touched3.update(map(tuple,points//8))
        anchors.extend(e.anchors.tolist());p=np.clip(e.probability,1/65536,1-1/65536)
        proxy.append((1 if e.op else-1)*np.log2(p/(1-p)))
    cost=add+prune;d=np.zeros(16,np.float32);d[0]=3;d[1]=add/cost;d[2]=prune/cost
    d[3]=dict(x2_add=0,x2_prune=1,x3_exchange=2,sr_count=3)[family]/3;d[4]=cost/max(budget,1)
    d[5]=(add-prune)/cost
    d[6]=sum(bool(trial.mask(1,c))-bool(state.mask(1,c))for c in touched1)/cost
    d[7]=sum(bool(trial.mask(2,c))-bool(state.mask(2,c))for c in touched2)/cost
    d[8]=np.mean([bin(state.mask(2,c)).count('1')/8 for c in touched2])
    d[9]=np.mean([bin(state.mask(3,c)).count('1')/8 for c in touched3])
    d[10]=np.mean([bin(state.mask(3,c)^trial.mask(3,c)).count('1')/8 for c in touched3])
    d[11]=np.mean([c in state.touched for c in touched3]);d[12]=remaining/max(budget,1)
    d[13]=np.log1p(budget)/np.log1p(max(cap,1));d[14]=np.mean(proxy)/16;d[15]=share
    return StructuralBundle(atoms,family,d,np.array(anchors,dtype=np.int64),add,prune,bool(native_band))


def propose_bundles(catalogue,state,add,prune,rng,budget,cap,remaining,share,pool_size=16,native_coverage=False):
    families=['x3_exchange','sr_count','x2_add','x2_prune']if add and prune else(['x2_add','sr_count']if add else['x2_prune','sr_count'])
    result=[];seen=set()
    for attempt in range(pool_size*3):
        family=families[attempt%len(families)];band=native_coverage and(attempt//len(families))%2==1 and family!='sr_count'
        centers=[]
        if band:
            if family in('x2_add','x3_exchange'):centers.extend(catalogue.band_centers['add'][3].tolist())
            if family in('x2_prune','x3_exchange'):centers.extend(catalogue.band_centers['prune'][0].tolist())
        center=int(rng.choice(centers))if centers else int(rng.randint(len(catalogue.parents)))
        bundle=build_bundle(catalogue,state,add,prune,center,family,rng,budget,cap,remaining,share,band)
        if bundle is None:continue
        signature=tuple((e.op,tuple(e.rows),tuple(e.targets.flatten()))for e in bundle.atoms)
        if signature in seen:continue
        seen.add(signature);result.append(bundle)
        if len(result)>=pool_size:break
    return result
