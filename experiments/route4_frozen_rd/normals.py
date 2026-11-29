"""GT-only KNN16 normals and sparse-graph sign orientation; no metric tuning."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import minimum_spanning_tree


def orient_signs(points,normals,knn=16):
    """Minimum spanning forest of kNN edges weighted by 1-|normal dot|.

    This is NOT Open3D's Delaunay orientation. Only signs change, never point
    positions, normal axes or magnitudes. No reconstructed cloud is consulted.
    """
    points=np.asarray(points,dtype=np.float64);normals=np.asarray(normals,dtype=np.float32)
    n=len(points);k=min(knn,n);width=k-1
    if width<1:raise ValueError('Too few GT points for normal orientation')
    index=np.empty((n,width),dtype=np.int32);cost=np.empty((n,width),dtype=np.float64)
    tree=cKDTree(points)
    for start in range(0,n,65536):
        end=min(n,start+65536);_,ids=tree.query(points[start:end],k=k,workers=2)
        ids=ids[:,1:]
        dots=(normals[start:end,None,:]*normals[ids]).sum(2)
        index[start:end]=ids
        cost[start:end]=1-np.minimum(1.,np.abs(dots))+1e-6
    graph=csr_matrix((cost.ravel(),index.ravel(),np.arange(n+1,dtype=np.int64)*width),shape=(n,n))
    forest=minimum_spanning_tree(graph);forest=(forest+forest.T).tocsr();forest.sort_indices()
    signs=np.zeros(n,dtype=np.int8);components=0
    for root in range(n):
        if signs[root]:continue
        components+=1;signs[root]=1;stack=[root]
        while stack:
            i=stack.pop()
            for j in forest.indices[forest.indptr[i]:forest.indptr[i+1]]:
                if not signs[j]:
                    signs[j]=signs[i]*(1 if np.dot(normals[i],normals[j])>=0 else -1)
                    stack.append(j)
    oriented=normals*signs[:,None]
    sample=np.arange(0,n,max(1,n//30000));neighbors=index[sample,:4]
    before=(normals[sample,None,:]*normals[neighbors]).sum(2)
    after=(oriented[sample,None,:]*oriented[neighbors]).sum(2)
    return oriented,dict(knn=knn,graph_edges=n*width,components=components,flipped_normals=int((signs<0).sum()),
        sampled_negative_neighbor_fraction_before=float((before<0).mean()),sampled_negative_neighbor_fraction_after=float((after<0).mean()),
        unchanged_planes=bool(np.array_equal(np.abs(oriented),np.abs(normals))),
        method='GT kNN minimum spanning forest, cost=1-abs(dot)+1e-6, sign propagation only; no RD optimization')
