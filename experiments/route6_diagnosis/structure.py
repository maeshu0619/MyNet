"""AE0/SR2のCodec入力同値類を調べる純粋な集合演算。学習や利得予測はしない。"""
import hashlib
import struct
import numpy as np


def keys(coords, level=0):
    x=np.asarray(coords)
    if x.ndim!=2 or x.shape[1]!=3 or not np.array_equal(x,np.rint(x)):
        raise ValueError('整数[N,3]座標が必要')
    if np.any(x<0)or np.any(x>=2**21):raise ValueError('正規化原点0の座標範囲外')
    q=x.astype(np.uint64)>>level
    return (q[:,0]<<42)|(q[:,1]<<21)|q[:,2]


def coordinates(packed):
    p=np.asarray(packed,dtype=np.uint64);mask=np.uint64(2**21-1)
    return np.c_[p>>42,(p>>21)&mask,p&mask].astype(np.int64)


def layers(coords):
    return [np.unique(keys(coords,i))for i in range(3)]


def compare(before,after):
    a,b=layers(before),layers(after)
    removed=np.setdiff1d(a[0],b[0],assume_unique=True);added=np.setdiff1d(b[0],a[0],assume_unique=True)
    changed=np.r_[removed,added];retained=np.intersect1d(a[2],b[2],assume_unique=True)
    changed_parents=keys(coordinates(changed),2)
    fine=int(np.isin(changed_parents,retained).sum())
    output=dict(N0_before=len(a[0]),N1_before=len(a[1]),N2_before=len(a[2]),
        N0_after=len(b[0]),N1_after=len(b[1]),N2_after=len(b[2]),
        Add=len(added),Prune=len(removed),X0_set_changed=bool(len(changed)),
        X2_added=len(np.setdiff1d(b[2],a[2],assume_unique=True)),
        X2_pruned=len(np.setdiff1d(a[2],b[2],assume_unique=True)),
        X0_edits_in_retained_X2=fine,X0_edits_in_changed_X2=len(changed)-fine,
        X2_unchanged=bool(np.array_equal(a[2],b[2])),
        N0_unchanged=len(a[0])==len(b[0]),N1_unchanged=len(a[1])==len(b[1]))
    output['codec_representation_unchanged']=output['X2_unchanged']and output['N0_unchanged']and output['N1_unchanged']
    for i in range(3):output['delta_N'+str(i)]=len(b[i])-len(a[i])
    output['X2_before_sha256']=hashlib.sha256(a[2].tobytes()).hexdigest()
    output['X2_after_sha256']=hashlib.sha256(b[2].tobytes()).hexdigest()
    return output


def saved_counts(path):
    raw=path.read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
    magic,ae,sr,voxel,x,y,z,n,latent=struct.unpack(fmt,raw[:size])
    if magic!=b'MYSP0001'or ae!=0 or sr!=2 or n!=2 or latent!=0 or any([x,y,z]):
        raise ValueError('対象のAE0/SR2・原点0 wrapperでない')
    return np.frombuffer(raw[size:size+8*n],dtype='<u8').astype(np.int64).tolist()


def null_pairs(original,edited,limit=32):
    """保存済みAdd/Pruneから同じX1内の対を抜き出す。性能選択ではない。"""
    a,b=layers(original)[0],layers(edited)[0]
    add=coordinates(np.setdiff1d(b,a,assume_unique=True));prune=coordinates(np.setdiff1d(a,b,assume_unique=True))
    by_parent={}
    for p,k in zip(prune,keys(prune,1)):by_parent.setdefault(int(k),[]).append(p)
    chosen=[];used=set()
    for p,k in zip(add,keys(add,1)):
        k=int(k)
        if k in used or not by_parent.get(k):continue
        chosen.append((p,by_parent[k][0]));used.add(k)
        if len(chosen)==limit:break
    if not chosen:raise ValueError('保存済みPlanに同X1のAdd/Prune対がない')
    target=set(map(tuple,np.asarray(original,dtype=np.int64)))
    for add,prune in chosen:target.remove(tuple(prune));target.add(tuple(add))
    result=np.asarray(sorted(target),dtype=np.int64);audit=compare(original,result)
    if not audit['codec_representation_unchanged']:raise RuntimeError('同値類対照の合成失敗')
    return result,dict(pairs=len(chosen),structure=audit,selection='first sorted saved Add/Prune pair per X1; no Actual-based ranking')


def null_adjust_coordinates(original,candidates,limit=32,undo=False):
    """既存Adjustの座標を合法Add/Pruneへ分解した同値対照。新しい位置は提案しない。"""
    original=np.asarray(original,dtype=np.int64);occupied=set(map(int,keys(original)))
    def count(level):
        k,n=np.unique(keys(original,level),return_counts=True);return dict(zip(map(int,k),map(int,n)))
    c1,c2=count(1),count(2);used=set();chosen=[];target=set(occupied)
    for i,c in enumerate(candidates):
        if c['operation']!='Adjust'or len(c['remove_coords'])!=1 or len(c['add_coords'])!=1:continue
        r=np.asarray(c['add_coords']if undo else c['remove_coords'],dtype=np.int64)
        a=np.asarray(c['remove_coords']if undo else c['add_coords'],dtype=np.int64)
        rk,ak=int(keys(r)[0]),int(keys(a)[0]);r1,a1=int(keys(r,1)[0]),int(keys(a,1)[0]);r2,a2=int(keys(r,2)[0]),int(keys(a,2)[0])
        if rk not in occupied or ak in occupied or {r2,a2}&used:continue
        x2_same=r2==a2 or(c2[r2]>1 and a2 in c2)
        dn1=0 if r1==a1 else int(a1 not in c1)-int(c1[r1]==1)
        if not x2_same or dn1:continue
        target.remove(rk);target.add(ak);used.update([r2,a2]);chosen.append(i)
        if len(chosen)==limit:break
    if not chosen:raise ValueError('既存Adjust内にGTに対して同値の対照がない')
    result=coordinates(np.asarray(sorted(target),dtype=np.uint64));proof=compare(original,result)
    if not proof['codec_representation_unchanged']:raise RuntimeError('同値対照が同値でない')
    return result,dict(pairs=len(chosen),candidate_indices=chosen,structure=proof,
        undo=undo,selection='existing Adjust coordinates, first eligible/disjoint X2, realized as Add+Prune; no performance ranking')
