"""編集座標を保持するRate/SR分離候補と、局所before/after構造トークン。"""
from dataclasses import dataclass
import numpy as np
import torch

from .route5_bundles import BundleCatalogue,clone_state,build_bundle
from .route5_x2_actions import EditEvent
from .hierarchical_occupancy import NEIGHBOR_OFFSETS
from .autonomous_context_arrays import RowIndex


@dataclass
class SpatialBundle:
    atoms:list
    family:str
    add:int
    prune:int
    anchors:np.ndarray
    token_anchors:np.ndarray
    raw_before:np.ndarray
    raw_after:np.ndarray
    present_before:np.ndarray
    present_after:np.ndarray
    descriptors:np.ndarray
    layout:dict
    native_band:bool=False


class SpatialCatalogue(BundleCatalogue):
    def __init__(self,universe,observation):
        super().__init__(universe);self.observation=observation
        self.lookup=[RowIndex(l.coordinates[:,1:].numpy())for l in observation.hierarchy.levels]
        self.empty_X2_lookup=RowIndex(universe['add_cells'])
        self.base_counts=observation.hierarchy.counts[0].numpy()


def state_counts(catalogue,state):
    result=catalogue.base_counts.copy();result[0]+=len(state.added)-len(state.removed)
    for level in range(1,5):result[level]+=sum(bool(mask)-bool(catalogue.u['base_masks'][level].get(c,0))for c,mask in state.overlay[level].items())
    return result


def occupancy(catalogue,state,level,coordinates):
    if level:
        return np.array([state.mask(level,c)!=0 for c in coordinates])
    rows=catalogue.u['support']['occupied'].find(coordinates)
    return np.array([(r>=0 and int(r)not in state.removed)or tuple(c)in state.added for c,r in zip(coordinates,rows)])


def raw_structure(catalogue,state,level,coordinates):
    """Encoder stemと同じ59入力。Native部分はGT参照のまま、編集後確率とは呼ばない。"""
    q=np.asarray(coordinates,np.int64);bits=np.arange(8)
    masks=np.array([state.mask(level,c)for c in q])if level else np.zeros(len(q),np.int64)
    siblings=np.array([state.mask(level+1,c//2)for c in q])if level<4 else np.zeros(len(q),np.int64)
    neighbors=(q[:,None]+np.array(NEIGHBOR_OFFSETS)[None]).reshape(-1,3)
    occupied=occupancy(catalogue,state,level,neighbors).reshape(-1,26)
    native=np.zeros((len(q),8),np.float32);index=catalogue.lookup[level].find(q);known=index>=0
    native[known]=catalogue.observation.native[level][index[known]].numpy()
    result=np.column_stack((((masks[:,None]>>bits)&1),((siblings[:,None]>>bits)&1),occupied,q%2,
        np.tile((torch.log1p(torch.tensor(state_counts(catalogue,state)[:3],dtype=torch.float32))/16).numpy(),(len(q),1)),
        np.full(len(q),level/4),np.full(len(q),level>=2),native,np.ones(len(q)))).astype(np.float32)
    return result,occupancy(catalogue,state,level,q)


def describe(catalogue,state,atoms,mode,budget,cap,remaining):
    """全実行位置をX1トークンへ分解。X0変更8bitは保持し平均で潰さない。"""
    u=catalogue.u;trial=clone_state(state);added=[];removed=[];anchor_by_x1={};all_anchors=[]
    for event in atoms:
        if not trial.legal(event):raise ValueError('空間候補に非合法操作')
        trial.apply(event)
        points=event.targets if event.op else u['xyz'][event.rows]
        if event.op:added.extend(map(tuple,points));references=event.anchors
        else:removed.extend(map(tuple,points));references=event.rows
        for point,anchor in zip(points,references):anchor_by_x1.setdefault(tuple(point//2),int(anchor))
        all_anchors.extend(event.anchors.tolist())
    q=np.array(sorted(anchor_by_x1),np.int64);anchors=np.array([anchor_by_x1[tuple(c)]for c in q],np.int64)
    before=[];after=[];pb=[];pa=[]
    for level in range(5):
        queries=u['xyz'][anchors]if not level else q//(2**(level-1))
        a,b=raw_structure(catalogue,state,level,queries);c,d=raw_structure(catalogue,trial,level,queries)
        before.append(a);after.append(c);pb.append(b);pa.append(d)
    b1=np.array([state.mask(1,c)for c in q]);a1=np.array([trial.mask(1,c)for c in q]);bits=np.arange(8)
    descriptor=np.zeros((len(q),16),np.float32)
    descriptor[:,:8]=((a1[:,None]>>bits)&1)-((b1[:,None]>>bits)&1)
    span=np.maximum(np.ptp(q,axis=0),1);descriptor[:,8:11]=(q-(q.min(0)+q.max(0))/2)/span
    descriptor[:,11]=float(mode=='rate');descriptor[:,12]=remaining/max(budget,1)
    descriptor[:,13]=np.log1p(budget)/np.log1p(max(cap,1));descriptor[:,15]=(len(added)-len(removed))/max(len(added)+len(removed),1)
    # GT probabilityは参照特徴だけ。編集後contextのgainではない。
    p2=u['support']['parent2'].find(q//2);known=p2>=0;descriptor[known,14]=u['prune_probability'][p2[known]]
    empty=catalogue.empty_X2_lookup.find(q//2);known_empty=(~known)&(empty>=0)
    descriptor[known_empty,14]=u['add_probability'][empty[known_empty]]
    levels={}
    for level in(2,3):
        coords=np.unique(q//(2**(level-1)),axis=0);old=np.array([state.mask(level,c)for c in coords]);new=np.array([trial.mask(level,c)for c in coords])
        neighbors=(coords[:,None]+np.array(NEIGHBOR_OFFSETS)[None]).reshape(-1,3)
        levels['X%d'%level]=dict(coordinates=coords.tolist(),before_mask=old.tolist(),after_mask=new.tolist(),
            before_neighbors=occupancy(catalogue,state,level,neighbors).reshape(-1,26).tolist(),
            after_neighbors=occupancy(catalogue,trial,level,neighbors).reshape(-1,26).tolist())
    layout=dict(mode=mode,X0_add=np.asarray(added,dtype=np.int64).reshape(-1,3).tolist(),
        X0_prune=np.asarray(removed,dtype=np.int64).reshape(-1,3).tolist(),X1_coordinates=q.tolist(),
        X1_before_mask=b1.tolist(),X1_after_mask=a1.tolist(),hierarchy=levels,
        delta_counts=(state_counts(catalogue,trial)-state_counts(catalogue,state)).tolist(),
        Native_context='GT参照。編集後のSOPA確率は完成PlanのActual以外では再計算しない。')
    if mode=='quality'and layout['delta_counts'][2]!=0:raise RuntimeError('品質候補でX2数が変化')
    return SpatialBundle(atoms,mode,len(added),len(removed),np.array(all_anchors),anchors,np.stack(before,1),np.stack(after,1),
        np.stack(pb,1),np.stack(pa,1),descriptor,layout)


def pure_atoms(catalogue,state,add,prune,center,rng,mode,budget,cap,remaining,native_band=False):
    family='sr_count'if mode=='quality'else('x3_exchange'if add and prune else'x2_add'if add else'x2_prune')
    base=build_bundle(catalogue,state,add,prune,center,family,rng,budget,cap,remaining,add/max(add+prune,1),native_band)
    if base is None:return None
    if mode=='quality':return base.atoms
    result=[e for e in base.atoms if e.coarse];trial=clone_state(state);a=add;p=prune
    for e in result:trial.apply(e);a-=e.cost if e.op else 0;p-=e.cost if not e.op else 0
    # 最後のquotaを構造操作で満たす。少数子セルは予算適合のためで、gain順ではない。
    count=min(len(catalogue.parents),max(64,4*(add+prune)));_,indices=catalogue.tree.query(catalogue.parents[center],k=count)
    for parent in catalogue.parents[np.atleast_1d(indices)]:
        candidates=[]
        if a:candidates += [catalogue.add_atom(i,rng)for i in catalogue.add.get(tuple(parent),())]
        if p:candidates += [catalogue.prune_atom(i)for i in catalogue.prune.get(tuple(parent),())]
        rng.shuffle(candidates)
        for e in candidates:
            if e.cost>(a if e.op else p)or not trial.legal(e):continue
            if e.op and trial.mask(2,e.cells[0])!=0:continue
            trial.apply(e);result.append(e)
            if e.op:a-=e.cost
            else:p-=e.cost
        if not a and not p:break
    return result if not a and not p else None


def spatial_candidates(catalogue,state,add,prune,rng,budget,cap,remaining,pool_size,native_coverage=False):
    result=[];seen=set()
    for attempt in range(pool_size*6):
        mode='rate'if attempt%2==0 else'quality';band=native_coverage and mode=='rate'and(attempt//2)%2==1
        centers=[]
        if band:
            if add:centers.extend(catalogue.band_centers['add'][3].tolist())
            if prune:centers.extend(catalogue.band_centers['prune'][0].tolist())
        center=int(rng.choice(centers))if centers else int(rng.randint(len(catalogue.parents)))
        atoms=pure_atoms(catalogue,state,add,prune,center,rng,mode,budget,cap,remaining,band)
        if not atoms:continue
        signature=tuple((e.op,tuple(e.rows),tuple(e.targets.flatten()))for e in atoms)
        if signature in seen:continue
        seen.add(signature);candidate=describe(catalogue,state,atoms,mode,budget,cap,remaining);candidate.native_band=bool(band);result.append(candidate)
        if len(result)==pool_size:break
    return result
