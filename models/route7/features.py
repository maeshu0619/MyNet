"""推論で取得可能な構造だけを特徴化する。PSNR/教師順位/候補品質を受け取らない。"""
import numpy as np

FEATURE_VERSION = 'route7_encoder_inputs_v1'


def parent_features(x):
    parent, inverse, count = np.unique(x//2, axis=0, return_inverse=True, return_counts=True)
    child = x%2; slot = child[:,0]*4+child[:,1]*2+child[:,2]
    mask = np.zeros(len(parent),np.int64)
    np.bitwise_or.at(mask,inverse,1<<slot)
    hist = np.bincount(count,minlength=9)[1:9]/max(len(parent),1)
    # mask値を連続量と解釈せず、軸別二つの半空間の占有率として表す。
    sides = [np.mean((mask&bits)!=0) for bits in (15,240,51,204,85,170)]
    return parent,list(hist)+sides+[len(parent)/max(len(x),1)]


def context_features(ordered_x2, n0, n1, voxel, original_grid, baseline_logits):
    x=np.asarray(ordered_x2,dtype=np.int64)
    if x.shape[1]==4:
        if np.any(x[:,0]!=0): raise ValueError('単一batch以外は未対応')
        x=x[:,1:]
    if len(np.unique(x,axis=0)) != len(x): raise ValueError('X2重複')
    values=[np.log(voxel),np.log1p(n0)/15.,np.log1p(n1)/15.,np.log1p(len(x))/15.,
            n0/max(n1,1)/8.,n1/max(len(x),1)/8.]
    # X2/X3/X4の親子mask統計。絶対座標のhashやframe名は使わない。
    for _ in range(3): x,stats=parent_features(x);values+=stats
    gt=np.asarray(original_grid,dtype=np.float64)
    extent=np.ptp(gt,axis=0)+1
    sample=gt[::max(1,len(gt)//4096)][:4096]/extent
    cov=np.cov(sample.T); eig=np.linalg.eigvalsh(cov)
    values+=list(np.sort(extent)/max(extent))+list(eig/max(float(eig.sum()),1e-12))
    values += [np.log1p(len(gt))/15., n0/max(len(gt),1)]
    logits=np.asarray(baseline_logits,dtype=np.float64).reshape(-1)
    values+=list(np.quantile(np.clip(logits,-30,30),[0,.1,.25,.5,.75,.9,1])/10.)
    values += [float(np.clip(logits,-30,30).mean()/10.),float(np.clip(logits,-30,30).std()/10.)]
    out=np.asarray(values,np.float32)
    if not np.isfinite(out).all(): raise ValueError('非有限の推論特徴')
    return out


def actions(n0,n1,n2, ratios0,ratios1):
    # Noneは無編集、(1,1)はPruneの既存streamをそのまま使う。
    rows=[dict(kind='NoEdit',n0=0,n1=0,ratio0=1.,ratio1=1.)]
    seen=set()
    for r1 in ratios1:
        for r0 in ratios0:
            a,b=round(n0*r0),round(n1*r1)
            if (a,b) in seen: continue
            seen.add((a,b))
            if not(n2<=b<=8*n2 and b<=a<=8*b): continue
            rows.append(dict(kind='Prune100' if(a,b)==(n0,n1) else 'Count',n0=a,n1=b,
                             ratio0=a/n0,ratio1=b/n1))
    return rows


def action_features(rows):
    values=[]
    for r in rows:
        a,b=r['ratio0']-1,r['ratio1']-1
        values.append([a,b,a*b,a*a,b*b,abs(a),abs(b),a-b,
            float(r['kind']=='NoEdit'),float(r['kind']=='Prune100'),float(r['kind']=='Count')])
    return np.asarray(values,np.float32)
