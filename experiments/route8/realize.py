"""旧realizerが棄却した合法count増加だけを修復する。RDの良否は選択しない。"""
import numpy as np
from experiments.route5_spatial.sr_diagnosis import correct_counts

def repair_increase(points,target0,target1,seed=0):
    points=np.asarray(points,np.int64);parents=np.unique(points//2,axis=0);cells=np.unique(points//4,axis=0)
    if not len(cells)<=target1<=8*len(cells) or not target1<=target0<=8*target1:return None
    need=target1-len(parents)
    if need<=0:return None
    lower,upper=points.min(0),points.max(0);occupied=set(map(tuple,parents));valid=[]
    # bbox外のX1親を先に除外する。旧関数は最初の無効親で終了していた。
    for cell in cells:
        for slot in np.ndindex(2,2,2):
            q=cell*2+slot
            if tuple(q) in occupied:continue
            p=np.maximum(2*q,lower)
            if np.all(p<=np.minimum(2*q+1,upper)):valid.append(tuple(p))
    if len(valid)<need:return None
    rng=np.random.RandomState(seed);order=rng.permutation(len(valid))[:need]
    augmented=np.concatenate([points,np.asarray([valid[i] for i in order],np.int64)])
    result=correct_counts(augmented,target0,target1,seed,fit_count_budget=True)
    if result is None:return None
    edited,_=result;before=set(map(tuple,points));after=set(map(tuple,edited))
    if not np.array_equal(np.unique(edited//4,axis=0),cells):raise RuntimeError('repairでX2が変化')
    if not np.array_equal(edited.min(0),lower) or not np.array_equal(edited.max(0),upper):raise RuntimeError('repairでbboxが変化')
    if len(edited)!=target0 or len(np.unique(edited//2,axis=0))!=target1:raise RuntimeError('repairのcounts不一致')
    return edited,dict(Add=len(after-before),Prune=len(before-after),target_counts=[target0,target1],
        X2_unchanged=True,legal_repair_used=True,repair_reason='exclude impossible X1 parents before sampling; no quality/rate heuristic')
