"""Exact dyadic set statistics and algebraic integer-CDF NLL decomposition."""
import json
import numpy as np
from scipy.spatial import cKDTree
from distributions import rows,SIX,OFFSETS


def geometry(reference,reconstruction):
    f=cKDTree(reconstruction).query(reference,workers=2)[0]**2
    b=cKDTree(reference).query(reconstruction,workers=2)[0]**2
    return dict(chamfer_squared_sum=float(f.mean()+b.mean()),d1_equivalent_mse=float(max(f.mean(),b.mean())),
                forward_mse=float(f.mean()),reverse_mse=float(b.mean()),max_point_distance=float(np.sqrt(max(f.max(),b.max()))))


def hierarchy(points,path=None):
    result=[];arrays={};child_counts={}
    for level in range(8):
        q=rows(points//(2**level));parents,inv=np.unique(q//2,axis=0,return_inverse=True)
        bit=1<<(4*(q[:,0]%2)+2*(q[:,1]%2)+q[:,2]%2)
        masks=np.zeros(len(parents),dtype=np.int64);np.bitwise_or.at(masks,inv,bit)
        hist=np.bincount(masks,minlength=256);freq=hist[hist>0]/len(parents)
        pop=np.array([bin(int(x)).count('1') for x in masks]);child_hist=np.bincount(pop,minlength=9)
        child_counts[level]={tuple(p):int(c) for p,c in zip(parents,pop)}
        arrays['level%d_coords'%level]=q;arrays['level%d_parent_inverse'%level]=inv
        arrays['level%d_parents'%level]=parents;arrays['level%d_parent_masks'%level]=masks
        occupied=set(map(tuple,q));degrees=[];d26=[];components=0;maximum=0;remaining=set(occupied)
        for p in q:
            degrees.append(sum(tuple(p+d) in occupied for d in SIX))
            d26.append(sum(tuple(p+d) in occupied for d in OFFSETS))
        while remaining:
            root=remaining.pop();stack=[root];count=0;components+=1
            while stack:
                p=np.array(stack.pop());count+=1
                for d in SIX:
                    t=tuple(p+d)
                    if t in remaining:remaining.remove(t);stack.append(t)
            maximum=max(maximum,count)
        distance=cKDTree(q).query(q,k=min(2,len(q)),workers=2)[0]
        nn=float(distance[:,1].mean()) if len(q)>1 else None
        result.append(dict(level=level,occupied=len(q),parents=len(parents),single_child_parents=int((pop==1).sum()),
            single_child_parent_ratio=float((pop==1).mean()),mask_entropy_per_parent=float(-(freq*np.log2(freq)).sum()),
            parent_is_above_fixed_domain_root=level==7,
            occupancy_mask_histogram=hist.tolist(),sibling_count_histogram=child_hist.tolist(),
            isolated6=int(np.count_nonzero(np.array(degrees)==0)),isolated26=int(np.count_nonzero(np.array(d26)==0)),
            mean_degree6=float(np.mean(degrees)),mean_degree26=float(np.mean(d26)),
            degree6_histogram=np.bincount(degrees,minlength=7).tolist(),connected_components6=components,
            largest_component_fraction6=maximum/len(q),nearest_neighbor_mean_in_level_units=nn))
    chains={}
    for start,name in [(0,'raw'),(2,'coded')]:
        q=rows(points//2**start);count=np.zeros(len(q),dtype=np.int64);alive=np.ones(len(q),dtype=bool)
        for level in range(start,7):
            key=q//2**(level-start+1)
            one=np.array([child_counts[level][tuple(p)]==1 for p in key])
            alive &= one;count+=alive
        chains[name+'_single_child_chain_mean']=float(count.mean())
        chains[name+'_single_child_chain_max']=int(count.max())
    if path is not None:np.savez_compressed(path,**arrays)
    return result,chains


def observations(path):
    result={};stage_index={}
    with np.load(path,allow_pickle=False) as z:
        stages=json.loads(str(z['sopa_stages']))
        for i,s in enumerate(stages):
            level=s['level'];idx=stage_index.get(level,0);stage_index[level]=idx+1
            prefix='sopa_stage_%03d_'%i
            for c,p,y in zip(z[prefix+'coords'],z[prefix+'probability'],z[prefix+'occupied']):
                key=(int(level),idx,*map(int,c))
                if key in result:raise ValueError('Duplicate native symbol key')
                result[key]=(float(p),int(y))
    return result


def nll(p,y):return -np.log2(p if y else 1.-p)


def decompose(before,after):
    a=observations(before);b=observations(after);common=a.keys()&b.keys();new=b.keys()-a.keys();removed=a.keys()-b.keys()
    fixed=context=context_unchanged=0.;changes=0;unchanged_affected=0
    for key in common:
        p0,y0=a[key];p1,y1=b[key]
        fixed+=nll(p0,y1)-nll(p0,y0)
        c=nll(p1,y1)-nll(p0,y1);context+=c
        if y0!=y1:changes+=1
        elif p0!=p1:context_unchanged+=c;unchanged_affected+=1
    topology=sum(nll(*b[k]) for k in new)-sum(nll(*a[k]) for k in removed)
    actual=sum(nll(*v) for v in b.values())-sum(nll(*v) for v in a.values())
    error=abs(actual-fixed-context-topology)
    if error>1e-6:raise ValueError('NLL decomposition does not close')
    return dict(shared_symbols=len(common),changed_labels=changes,unchanged_label_symbols_with_changed_CDF=unchanged_affected,
        new_symbols=len(new),removed_symbols=len(removed),fixed_baseline_CDF_label_delta_bits=float(fixed),
        recalculated_context_delta_bits=float(context),context_delta_on_unchanged_labels_bits=float(context_unchanged),
        topology_NLL_delta_bits=float(topology),actual_integer_CDF_NLL_delta_bits=float(actual),closure_error=float(error),
        scope='NLL not physical bytes; fixed-CDF term is a counterfactual diagnostic, not Actual codec rate')
