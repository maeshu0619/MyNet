"""具体的な整数座標を持つ疎な候補。採択は学習方策に任せる。"""
import hashlib
import numpy as np
from scipy.spatial import cKDTree
from models.route7.features import action_features
from models.route8.features import context_extra,encode_extra

FAMILIES=['Stop','StartPrune','StartGT','Count','Add','Prune','Swap','FineAdd','FinePrune']
SLOTS=np.asarray(list(np.ndindex(2,2,2)),np.int64)

def canonical(x):return np.unique(np.asarray(x,np.int64).reshape(-1,3),axis=0)
def counts(x):return [len(x),len(canonical(x//2)),len(canonical(x//4))]
def digest(x):return hashlib.sha256(canonical(x).tobytes()).hexdigest()

def roots(inp,mode='novel'):
    rows=[dict(kind='NoEdit',family='Stop',n0=0,n1=0,ratio0=1.,ratio1=1.)]
    from experiments.native_rd_search.pilot import header
    n0,n1=header(inp['baseline']['actual']['streams'][1])['counts']
    rows.append(dict(kind='NoEdit',family='StartGT',n0=n0,n1=n1,ratio0=n0/inp['n0'],ratio1=n1/inp['n1']))
    pairs=[(r0,r1) for r1 in (.86,.92,.96,1.,1.04,1.08,1.12) for r0 in (.92,.96,.98,1.,1.02,1.06,1.12)]
    if mode=='union':pairs += [(r0,r1) for r1 in (.85,.9,.95,1.,1.05) for r0 in (.9,.95,.975,1.,1.025,1.05,1.1)]
    elif mode!='novel':raise ValueError('未知のCount候補規則')
    seen=set()
    for r0,r1 in pairs:
            a,b=round(inp['n0']*r0),round(inp['n1']*r1)
            if (a,b) in seen:continue
            if not inp['n2']<=b<=8*inp['n2'] or not b<=a<=8*b:continue
            seen.add((a,b))
            same=(a,b)==(inp['n0'],inp['n1'])
            rows.append(dict(kind='Prune100' if same else 'Count',family='StartPrune' if same else 'Count',
                n0=a,n1=b,ratio0=a/inp['n0'],ratio1=b/inp['n1']))
    return rows

def sparse_subset(x,limit):
    # 空間座標の固定hashによる被覆。圧縮効果やNode数による順位ではない。
    x=canonical(x)
    if len(x)<=limit:return x
    h=(x[:,0]*73856093)^(x[:,1]*19349663)^(x[:,2]*83492791)
    return x[np.argsort(h,kind='stable')[:limit]]

def proposals(points,inp,native,limit=32):
    x=canonical(points);n0,n1,n2=counts(x);cells,inverse,size=np.unique(x//4,axis=0,return_inverse=True,return_counts=True)
    occupied=set(map(tuple,cells));lower=x.min(0);upper=x.max(0)
    rows=[dict(kind='Count',family='Stop',n0=n0,n1=n1,ratio0=n0/inp['n0'],ratio1=n1/inp['n1'])]
    for d0,d1 in ((-.01,0),(.01,0),(0,-.02),(0,.02),(-.02,-.02),(.02,.02)):
        a,b=round(n0*(1+d0)),round(n1*(1+d1))
        if n2<=b<=8*n2 and b<=a<=8*b:
            rows.append(dict(kind='Count',family='Count',n0=a,n1=b,ratio0=a/inp['n0'],ratio1=b/inp['n1']))
    srcs=sparse_subset(cells,limit);empty=[]
    for c in srcs:
        for s in SLOTS:
            q=(c//2)*2+s
            if tuple(q) not in occupied and np.all(4*q<=upper) and np.all(4*q+3>=lower):empty.append(q)
    empties=sparse_subset(empty,limit) if len(empty) else np.empty((0,3),np.int64)
    tree=cKDTree(x)
    pcoords,pcount=np.unique(x//2,axis=0,return_counts=True);parent_counts=dict(zip(map(tuple,pcoords),map(int,pcount)))
    def row(family,remove,add,src,dst):
        remove=canonical(remove);add=canonical(add)
        a=n0+len(add)-len(remove);changes={}
        for p in remove:changes[tuple(p//2)]=changes.get(tuple(p//2),0)-1
        for p in add:changes[tuple(p//2)]=changes.get(tuple(p//2),0)+1
        b=n1+sum(int(parent_counts.get(p,0)+d>0)-int(parent_counts.get(p,0)>0) for p,d in changes.items())
        rows.append(dict(kind='Count',family=family,n0=a,n1=b,ratio0=a/inp['n0'],ratio1=b/inp['n1'],
            remove=remove.tolist(),add=add.tolist(),src=list(map(int,src)),dst=list(map(int,dst))))
    for q in empties:
        near=x[int(tree.query(q*4+1.5)[1])];p=np.minimum(np.maximum(near,q*4),q*4+3)
        p=np.minimum(np.maximum(p,lower),upper)
        row('Add',[],[p],q,q)
    for c in srcs:
        group=x[inverse==np.where((cells==c).all(1))[0][0]]
        # bboxを変える候補を除き、原点の暗黙移動を防ぐ。
        if np.any(group==lower) or np.any(group==upper):continue
        row('Prune',group,[],c,c)
        sibling=next((q for q in empties if np.array_equal(q//2,c//2)),None)
        if sibling is not None:
            # 同一X3内の具体的配置を保持した交換。操作数を実X0差分で課金する。
            moved=group+(sibling-c)*4
            if np.all(moved>=lower) and np.all(moved<=upper):row('Swap',group,moved,c,sibling)
        p=group[0]
        if len(group)>1:
            parent_count=np.sum((group//2==p//2).all(1))
            if parent_count>1:row('FinePrune',[p],[],c,c)
        candidates=canonical(np.concatenate([p+np.eye(3,dtype=np.int64),p-np.eye(3,dtype=np.int64)]))
        candidates=[v for v in candidates if tuple(v//4)==tuple(c) and tuple(v) not in set(map(tuple,group)) and np.all(v>=lower) and np.all(v<=upper)]
        if candidates:row('FineAdd',[],[candidates[0]],c,c)
    return rows

def features(inp,entry,rows,points=None,native=None):
    import torch
    context,q=context_extra(inp,entry);extra=encode_extra(context,q,rows)
    s=np.zeros((len(rows),41),np.float32)
    cells=canonical(points//4) if points is not None else np.empty((0,3),np.int64)
    occupied=set(map(tuple,cells));extent=np.maximum(np.ptp(cells,0),1) if len(cells) else np.ones(3)
    native=native or {}
    for i,a in enumerate(rows):
        s[i,FAMILIES.index(a['family'])]=1
        if 'src' not in a:continue
        src=np.array(a['src']);dst=np.array(a['dst']);before=src//2*2+SLOTS
        after=set(occupied)
        if a['family'] in ('Prune','Swap'):after.discard(tuple(src))
        if a['family'] in ('Add','Swap'):after.add(tuple(dst))
        s[i,9:17]=[tuple(p) in occupied for p in before];s[i,17:25]=[tuple(p) in after for p in before]
        s[i,25:29]=[(len(a['add'])-len(a['remove']))/max(inp['n0'],1),(a['n1']-inp['n1'])/max(inp['n1'],1),(len(after)-len(occupied))/max(len(cells),1),float(not np.array_equal(src//2,dst//2))]
        s[i,29:32]=(src-cells.min(0))/extent;s[i,32:35]=(dst-cells.min(0))/extent
        # 入力GTのCDF観測。編集後の確率やgainとは呼ばない。
        s[i,35:37]=[native.get(tuple(src),.5),native.get(tuple(dst),.5)]
        for j,c in enumerate((src,dst)):
            s[i,37+j*2]=sum(tuple(c+v) in occupied for v in np.r_[np.eye(3,dtype=np.int64),-np.eye(3,dtype=np.int64)])/6
            s[i,38+j*2]=sum(tuple(c+np.array(v)-1) in occupied for v in np.ndindex(3,3,3) if v!=(1,1,1))/26
    return tuple(torch.from_numpy(v) for v in (inp['context'],action_features(rows),extra,s))

def apply(points,a):
    x=canonical(points);before=set(map(tuple,x));remove=set(map(tuple,a.get('remove',[])));add=set(map(tuple,a.get('add',[])))
    if not remove<=before or add&before or remove&add:raise ValueError('不合法なAdd/Prune候補')
    result=canonical(list((before-remove)|add))
    if not len(result):raise ValueError('全Pruneは禁止')
    return result
