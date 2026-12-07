"""整数Voxel行の辞書順を保ち、構造化dtypeのsortを避ける。"""
import numpy as np


def unique_rows(x,axis=0,return_index=False,return_inverse=False,return_counts=False):
    x=np.asarray(x)
    if x.ndim!=2 or x.shape[1]!=3:raise ValueError('整数[N,3]専用')
    if axis!=0:raise ValueError('axis=0専用')
    if not len(x) or not np.issubdtype(x.dtype,np.integer):
        return np.unique(x,axis=0,return_index=return_index,return_inverse=return_inverse,return_counts=return_counts)
    lo=x.min(0).astype(object);hi=x.max(0).astype(object);span=hi-lo+1
    if int(np.prod(span))>np.iinfo(np.int64).max:
        return np.unique(x,axis=0,return_index=return_index,return_inverse=return_inverse,return_counts=return_counts)
    v=x.astype(np.int64)-np.asarray(lo,np.int64)
    key=(v[:,0]*int(span[1])+v[:,1])*int(span[2])+v[:,2]
    result=np.unique(key,return_index=True,return_inverse=return_inverse,return_counts=return_counts)
    values=[x[result[1]]]
    if return_index:values.append(result[1])
    i=2
    if return_inverse:values.append(result[i]);i+=1
    if return_counts:values.append(result[i])
    return tuple(values) if len(values)>1 else values[0]
