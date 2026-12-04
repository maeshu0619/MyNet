"""全9点を残す有限候補Oracle。Network/RDOの実性能とは区別する。"""
import numpy as np
from scipy.interpolate import PchipInterpolator,Akima1DInterpolator
from utils.bdrate.curves import bd_rate


def cubics(x,y,method):
    """曲線ごとに異なるxをbatch化。SciPy 1.8の定義と照合する。"""
    x=np.asarray(x,float);y=np.asarray(y,float)
    if x.shape!=y.shape or x.ndim!=2 or np.any(np.diff(x,axis=1)<=0):raise ValueError('strictly ascending x required')
    h=np.diff(x,axis=1);s=np.diff(y,axis=1)/h
    if method=='pchip':d=PchipInterpolator._find_derivatives(x.T,y.T).T
    elif method=='akima':
        # SciPy 1.8 Akimaの重み定義。閾値maxは各曲線内で計算しbatchを混ぜない。
        m=np.empty((len(x),x.shape[1]+3));m[:,2:-2]=s
        m[:,1]=2*m[:,2]-m[:,3];m[:,0]=2*m[:,1]-m[:,2]
        m[:,-2]=2*m[:,-3]-m[:,-4];m[:,-1]=2*m[:,-2]-m[:,-3]
        d=.5*(m[:,3:]+m[:,:-3]);dm=np.abs(np.diff(m,axis=1));a,b=dm[:,2:],dm[:,:-2]
        total=a+b;mask=total>1e-9*total.max(axis=1,keepdims=True)
        np.divide(a*m[:,1:-2]+b*m[:,2:-1],total,out=d,where=mask)
    else:raise ValueError(method)
    c2=(3*s-2*d[:,:-1]-d[:,1:])/h
    c3=(d[:,:-1]+d[:,1:]-2*s)/h**2
    return y[:,:-1],d[:,:-1],c2,c3


def integrate(x,coeff,low,high):
    low=np.broadcast_to(low,(len(x),));high=np.broadcast_to(high,(len(x),))
    if np.any(low<x[:,0])or np.any(high>x[:,-1])or np.any(high<=low):raise ValueError('No extrapolation')
    left=np.maximum(x[:,:-1],low[:,None]);right=np.minimum(x[:,1:],high[:,None])
    valid=right>left;u=np.where(valid,left-x[:,:-1],0.);v=np.where(valid,right-x[:,:-1],0.)
    return sum((c*(v**(i+1)-u**(i+1))/(i+1)).sum(axis=1)for i,c in enumerate(coeff))


def enumerate_oracle(base,candidates,batch=4096):
    """4^9など全組合せを列挙。非単調な組合せは全体をinvalidとし、点を消さない。"""
    names=list(candidates);n=len(names);k=len(base)
    if k!=9 or any(len(v)!=9 for v in candidates.values()):raise ValueError('All nine points required')
    rate=np.array([[candidates[name][i]['bits']for name in names]for i in range(k)])
    qualities={m:np.array([[candidates[name][i][m+'_psnr']for name in names]for i in range(k)])for m in ['d1','d2']}
    result=dict(candidate_names=names,total_combinations=n**k,valid_combinations=0,
        role='finite Validation diagnostic Oracle; no Test tuning or learned-policy claim',methods={})
    for method in ['akima','pchip']:
        factory=Akima1DInterpolator if method=='akima'else PchipInterpolator
        anchor={};fixed={}
        for m in ['d1','d2']:
            q=np.array([p[m+'_psnr']for p in base])[::-1];b=np.log10([p['bits']for p in base])[::-1]
            anchor[m]=factory(q,b).antiderivative()
            fixed[m]=(float(max(q[0],qualities[m][-1].max())),float(min(q[-1],qualities[m][0].min())))
            if fixed[m][0]>=fixed[m][1]:raise ValueError('固定共通品質区間がない')
        best={};valid_total=0
        for start in range(0,n**k,batch):
            ids=np.arange(start,min(start+batch,n**k),dtype=np.int64)
            choice=(ids[:,None]//n**np.arange(k))%n
            r=rate[np.arange(k),choice];q={m:qualities[m][np.arange(k),choice]for m in ['d1','d2']}
            valid=(np.diff(r,axis=1)<0).all(axis=1)
            for m in ['d1','d2']:valid&=(np.diff(q[m],axis=1)<0).all(axis=1)
            valid_total+=int(valid.sum())
            if not valid.any():continue
            choice=choice[valid];y=np.log10(r[valid,::-1]);scores={'fixed':[],'standard':[]}
            for m in ['d1','d2']:
                x=q[m][valid,::-1];c=cubics(x,y,method);gtq=np.array([p[m+'_psnr']for p in base])
                for mode in ['fixed','standard']:
                    low,high=fixed[m]if mode=='fixed'else(np.maximum(x[:,0],gtq.min()),np.minimum(x[:,-1],gtq.max()))
                    delta=(integrate(x,c,low,high)-(anchor[m](high)-anchor[m](low)))/(high-low)
                    scores[mode].append(100*np.expm1(np.log(10)*delta))
            scores={mode:np.stack(v,axis=1)for mode,v in scores.items()}
            objectives=dict(joint_fixed=scores['fixed'].max(axis=1),joint_standard=scores['standard'].max(axis=1),
                D1_only_fixed=scores['fixed'][:,0],D2_only_fixed=scores['fixed'][:,1],
                D1_only_standard=scores['standard'][:,0],D2_only_standard=scores['standard'][:,1])
            for name,values in objectives.items():
                i=int(values.argmin());value=float(values[i])
                if name not in best or value<best[name]['score']:
                    best[name]=dict(score=value,choices=[names[j]for j in choice[i]],fixed_BD=scores['fixed'][i].tolist(),
                                    standard_BD=scores['standard'][i].tolist())
        for entry in best.values():
            rows=[candidates[name][i]for i,name in enumerate(entry['choices'])]
            entry['points']=rows;entry['checked_BD']={}
            for m in ['d1','d2']:
                entry['checked_BD'][m]={}
                for interpolation in ['akima','pchip']:
                    entry['checked_BD'][m][interpolation]={}
                    for mode in ['fixed','standard']:
                        checked=bd_rate([p['bits']for p in base],[p[m+'_psnr']for p in base],
                            [p['bits']for p in rows],[p[m+'_psnr']for p in rows],method=interpolation,
                            interval=fixed[m]if mode=='fixed'else None)
                        entry['checked_BD'][m][interpolation][mode]=checked
                        if interpolation==method:
                            j=0 if m=='d1'else 1
                            if checked['status']!='ok'or abs(checked['bd_rate_percent']-entry[mode+'_BD'][j])>1e-8:
                                raise RuntimeError('batch Oracleと既存BD関数が一致しない')
        result['methods'][method]=dict(best=best,fixed_intervals=fixed,valid_combinations=valid_total,
            invalid_combinations=n**k-valid_total)
        result['valid_combinations']=valid_total
    return result
