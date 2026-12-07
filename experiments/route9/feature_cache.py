"""固定ファイルの観測だけを再利用し、現在の占有・count特徴は更新する。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
from .array_ops import unique_rows


@lru_cache(maxsize=32)
def _stats(path,size,mtime):
    with np.load(path) as cache:logit=np.clip(cache['logits'].reshape(-1).astype(np.float64),-30,30)
    p=1/(1+np.exp(-logit));entropy=-(p*np.log(p+1e-12)+(1-p)*np.log(1-p+1e-12)).mean()
    return np.quantile(logit,[0,.1,.25,.5,.75,.9,1])/10.,float(entropy),float(logit.mean()/10),float(logit.std()/10)


def stats(path):
    p=Path(path);s=p.stat();return _stats(str(p),s.st_size,s.st_mtime_ns)


def context_extra(inp,entry):
    q,entropy,_,_=stats(inp['logits']);v=inp['baseline']['voxel_size'];spacing=entry['nearest_median']
    n0,n1,n2=inp['n0'],inp['n1'],inp['n2']
    values=[np.log(v/spacing),10*np.log(inp['prune']['bits']/inp['baseline']['bits']),np.log1p(inp['prune']['bits']/n2),
        np.log(n0/n2)/np.log(64),n1/(8.*n2),entropy,n0/entry['points'],np.log1p(entry['density']*spacing**3)]
    return np.asarray(values,np.float32),np.asarray(q,np.float32)


def structural_context(initial,cells,n0,n1,logits,grid_count):
    out=initial['context'].copy();n2=len(cells)
    out[1:6]=[np.log1p(n0)/15,np.log1p(n1)/15,np.log1p(n2)/15,n0/n1/8,n1/n2/8]
    x=cells;offset=6
    for _ in range(3):
        parent,inv,count=unique_rows(x//2,return_inverse=True,return_counts=True)
        slot=(x%2)*[4,2,1];mask=np.zeros(len(parent),np.int64);np.bitwise_or.at(mask,inv,1<<slot.sum(1))
        values=list(np.bincount(count,minlength=9)[1:9]/max(len(parent),1))+[
            np.mean((mask&bits)!=0) for bits in (15,240,51,204,85,170)]+[len(parent)/len(x)]
        out[offset:offset+15]=values;offset+=15;x=parent
    q,_,mean,std=stats(logits);out[58]=n0/grid_count;out[59:]=list(q)+[mean,std]
    return out
