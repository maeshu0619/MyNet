"""品質ラベルを一切入力しない、密度・SR信頼度・符号量の正規化特徴。"""
import numpy as np
from models.route7.features import actions,action_features
VERSION='route8_relative_rate_sr_v1'

def context_extra(inp,entry):
    cache=np.load(inp['logits']);logit=np.clip(cache['logits'].reshape(-1).astype(np.float64),-30,30)
    probability=1./(1.+np.exp(-logit));entropy=-(probability*np.log(probability+1e-12)+(1-probability)*np.log(1-probability+1e-12)).mean()
    quantiles=np.quantile(logit,[0,.1,.25,.5,.75,.9,1])/10.
    # 絶対座標の単位やデータセットIDではなく、近傍距離・占有数比で条件付ける。
    v=inp['baseline']['voxel_size'];spacing=entry['nearest_median'];n0,n1,n2=inp['n0'],inp['n1'],inp['n2']
    values=[np.log(v/spacing),10.*np.log(inp['prune']['bits']/inp['baseline']['bits']),
        np.log1p(inp['prune']['bits']/n2),np.log(n0/n2)/np.log(64),n1/(8.*n2),
        float(entropy),n0/entry['points'],np.log1p(entry['density']*spacing**3)]
    return np.asarray(values,np.float32),np.asarray(quantiles,np.float32)

def encode_extra(context,quantiles,choices):
    values=[];xp=np.array([0,.1,.25,.5,.75,.9,1])
    for a in choices:
        density=a['ratio0']/a['ratio1']
        # 基準classifierの分位を利用するだけで、候補別SRやGT品質を計算しない。
        fraction=np.clip(float(np.exp(context[3]*np.log(64)))/(64.*max(float(context[4]),1e-6))*density,0.,1.)
        threshold=float(np.interp(1-fraction,xp,quantiles))
        values.append(np.r_[context,[density-1.,a['ratio1']-1.,threshold,(a['ratio0']-1.)*(a['ratio1']-1.)]])
    return np.asarray(values,np.float32)

def candidate_set(inp,frozen7,mode='coarse'):
    rows=actions(inp['n0'],inp['n1'],inp['n2'],[.9,.95,.975,1.,1.025,1.05,1.1],[.85,.9,.95,1.,1.05])
    if mode=='coarse':return rows
    if mode!='unified':raise ValueError('未知の候補生成方式')
    import torch
    previous=torch.get_num_threads();torch.set_num_threads(2)
    try:
        with torch.no_grad():s=frozen7(torch.from_numpy(inp['context']),torch.from_numpy(action_features(rows)))[0]
    finally:torch.set_num_threads(previous)
    centre=rows[int(s.argmax())]
    r0,r1=(1.,1.) if centre['kind']=='NoEdit' else (centre['ratio0'],centre['ratio1'])
    proposed=[(r0-.0125,r1),(r0+.0125,r1),(r0,r1-.025),(r0,r1+.025)]
    seen={(r['n0'],r['n1']) for r in rows}
    for a,b in proposed:
        a=float(np.clip(a,.85,1.15));b=float(np.clip(b,.8,1.1));n0,n1=round(inp['n0']*a),round(inp['n1']*b)
        if (n0,n1) in seen or not inp['n2']<=n1<=8*inp['n2'] or not n1<=n0<=8*n1:continue
        rows.append(dict(kind='Count',n0=n0,n1=n1,ratio0=n0/inp['n0'],ratio1=n1/inp['n1']))
        seen.add((n0,n1))
    return rows
