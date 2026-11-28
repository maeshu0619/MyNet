"""Signed-CDF coverage for route 3, never final action selection.

Keep adverse, neutral and promising legal sites rather than losing rare
coded-cell changes in a uniform reservoir. No candidate is Actual-encoded
here. Native fixed-context gain is an observation, not an Actual label.
"""
import numpy as np


def signed_reservoir(indices, gain, count, rng):
    indices=np.asarray(indices,dtype=np.int64)
    if len(indices)<=count:return indices
    bands=np.digitize(np.asarray(gain),[-8.,-4.,-1.,0.,1.,4.,8.])
    groups=[rng.permutation(indices[bands==b]) for b in range(8)]
    cursors=np.zeros(8,dtype=int); selected=[]
    while len(selected)<count:
        active=[b for b,g in enumerate(groups) if cursors[b]<len(g)]
        if not active:break
        take=max((count-len(selected))//len(active),1)
        for b in active:
            size=min(take,len(groups[b])-cursors[b],count-len(selected))
            selected.extend(groups[b][cursors[b]:cursors[b]+size]);cursors[b]+=size
    return np.asarray(selected,dtype=np.int64)


def balanced_pairs(rows,cells,probability,occupied,scale,spatial_pairs,limit,rng,full=False):
    from scipy.spatial import cKDTree
    from .autonomous_context_arrays import RowIndex,first_rows
    empty=cells[~occupied]
    lower=empty*scale;upper=lower+scale-1
    if len(empty):
        _,near=cKDTree(rows).query((lower+upper)/2.,k=min(8,len(rows)),workers=2)
        near=np.asarray(near).reshape(len(empty),-1)
    else:near=np.empty((0,min(8,len(rows))),dtype=np.int64)
    target=np.maximum(np.minimum(rows[near],upper[:,None,:]),lower[:,None,:])
    valid=(np.abs(target-rows[near]).max(2)<=1)&(target!=rows[near]).any(2)
    pairs=np.concatenate((np.c_[near[valid],target[valid]],spatial_pairs))
    if full:
        from .autonomous_context_proposals import cell_counts
        _,inverse,counts=cell_counts(rows//scale)
        singleton=np.flatnonzero(counts[inverse]==1)
        directions=np.asarray([d for d in np.ndindex(3,3,3) if d!=(1,1,1)])-1
        targets=rows[singleton,None,:]+directions[None,:,:]
        ids=np.broadcast_to(singleton[:,None],targets.shape[:2])
        pairs=np.r_[pairs,np.c_[ids.reshape(-1),targets.reshape(-1,3)]]
    valid=((pairs[:,1:]>=rows.min(0))&(pairs[:,1:]<=rows.max(0))).all(1)
    valid &= RowIndex(rows).find(pairs[:,1:])<0
    pairs=pairs[valid];pairs=pairs[first_rows(pairs)]
    if full:return pairs
    index=RowIndex(cells).find(pairs[:,1:]//scale)
    gain=np.zeros(len(pairs));known=index>=0
    odds=np.log2(probability)-np.log2(1.-probability)
    gain[known]=odds[index[known]]
    return pairs[signed_reservoir(np.arange(len(pairs)),gain,limit,rng)]
