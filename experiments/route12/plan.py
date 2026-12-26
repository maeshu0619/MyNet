"""Exact sparse edit algebra and multiresolution occupancy deltas.

No learned outputs or Codec observations are cached by this module.
"""
from dataclasses import dataclass
import numpy as np
from experiments.route9.array_ops import unique_rows
from models.utils.pointcloud.autonomous_context_arrays import RowIndex


def rows(x):
    return unique_rows(np.asarray(x,dtype=np.int64).reshape(-1,3))


def subtract(a,b):
    return a[RowIndex(b).find(a)<0] if len(a) and len(b) else a.copy()


def compile_atomic(original,actions,families=('Add','Prune','Adjust')):
    """Preserve sequential legality with one coordinate index, emitting only deltas."""
    chosen=[a for a in actions if a['operation'] in families]
    if not chosen:return Plan([],[])
    blocks=[original];lengths=[]
    for a in chosen:
        remove=np.asarray(a['remove_coords'],np.int64).reshape(-1,3)
        add=np.asarray(a['add_coords'],np.int64).reshape(-1,3)
        blocks.extend((remove,add));lengths.append((len(remove),len(add)))
    coords,inverse=unique_rows(np.concatenate(blocks),return_inverse=True)
    before=np.zeros(len(coords),bool);before[inverse[:len(original)]]=True
    occupied=before.copy();offset=len(original)
    for a,(nr,na) in zip(chosen,lengths):
        remove=np.unique(inverse[offset:offset+nr]);offset+=nr
        add=np.unique(inverse[offset:offset+na]);offset+=na
        if not occupied[remove].all() or occupied[np.setdiff1d(add,remove)].any():continue
        if a['operation']=='Adjust':
            if len(remove)!=1 or len(add)!=1:raise ValueError('Non-atomic Adjust')
            if not 0<np.abs(coords[add[0]]-coords[remove[0]]).max()<=1:raise ValueError('Illegal Adjust distance')
        elif (a['operation']=='Add' and len(remove)) or (a['operation']=='Prune' and len(add)):
            raise ValueError('Operation and coordinates disagree')
        occupied[remove]=False;occupied[add]=True
    return Plan(coords[before&~occupied],coords[~before&occupied])


@dataclass
class Plan:
    remove: np.ndarray
    add: np.ndarray

    def __post_init__(self):
        self.remove,self.add=rows(self.remove),rows(self.add)
        if len(self.remove) and (RowIndex(self.add).find(self.remove)>=0).any():
            raise ValueError('A normalized Plan cannot both remove and add a voxel')

    @classmethod
    def difference(cls,before,after):
        before,after=rows(before),rows(after)
        return cls(subtract(before,after),subtract(after,before))

    def contains(self,original,query):
        return ((RowIndex(original).find(query)>=0)&(RowIndex(self.remove).find(query)<0)) | (RowIndex(self.add).find(query)>=0)

    def then(self,other,original):
        # Validate against the virtual first result, without materializing it.
        if not self.contains(original,other.remove).all():
            raise ValueError('The next Plan removes an absent voxel')
        if self.contains(original,other.add).any():
            raise ValueError('The next Plan adds an occupied voxel')
        return Plan(rows(np.r_[subtract(self.remove,other.add),subtract(other.remove,self.add)]),
                    rows(np.r_[subtract(self.add,other.remove),subtract(other.add,self.remove)]))

    def apply(self,original):
        if (RowIndex(original).find(self.remove)<0).any() or (RowIndex(original).find(self.add)>=0).any():
            raise ValueError('Plan conflicts with its original input')
        return rows(np.r_[subtract(original,self.remove),self.add])


class Hierarchy:
    """Original counts plus touched-cell deltas.

    Level zero explicitly returns all edited X0 keys. Feature paths must use
    n0() and levels >= 1 to avoid materializing an intermediate X0 array.
    """
    def __init__(self,original,levels=range(8)):
        self.original_count=len(original)
        self.levels={l:unique_rows(original//2**l,return_counts=True) for l in levels}

    def n0(self,plan):
        return self.original_count-len(plan.remove)+len(plan.add)

    def update(self,plan,level):
        keys,counts=self.levels[level]
        deleted,dn=unique_rows(plan.remove//2**level,return_counts=True)
        added,an=unique_rows(plan.add//2**level,return_counts=True)
        # Build only the much smaller changed-cell table. Original X0 is not revisited.
        touched,inverse=unique_rows(np.r_[deleted,added],return_inverse=True)
        delta=np.zeros(len(touched),dtype=np.int64)
        np.add.at(delta,inverse[:len(deleted)],-dn)
        np.add.at(delta,inverse[len(deleted):],an)
        ids=RowIndex(keys).find(touched)
        result=counts.copy()
        known=ids>=0
        result[ids[known]]+=delta[known]
        if (result<0).any() or (delta[~known]<0).any():raise ValueError('Negative occupancy')
        kept=keys[result>0];mass=result[result>0]
        new=(~known)&(delta>0)
        combined=np.r_[kept,touched[new]];values=np.r_[mass,delta[new]]
        order=np.lexsort(combined.T[::-1])
        return combined[order],values[order]
