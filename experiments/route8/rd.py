"""旧評価を優先し、非単調rateの外部曲線は全点の診断値を別記する。"""
import math
import numpy as np
from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
from utils.bdrate.curves import bd_rate
from experiments.route6_diagnosis.analyze import matched as strict_matched

def knots(rows,metric,key='bits'):
    q=np.asarray([r[metric+'_psnr'] for r in rows]);b=np.asarray([r[key] for r in rows])
    if not np.isfinite(q).all() or not np.isfinite(b).all() or (b<=0).any():raise ValueError('全9点の有限RD値が必要')
    order=np.argsort(q,kind='stable');q=q[order];b=b[order]
    if (np.diff(q)<=0).any():raise ValueError('同一品質の異なるknotsは任意に除外しない')
    return q,np.log10(b)

def matched(base,row,metric,method='pchip'):
    try:return strict_matched(base,row,metric,method)
    except ValueError as error:
        if 'Nonmonotonic rate versus PSNR' not in str(error):raise
    q,b=knots(base,metric);target=row[metric+'_psnr']
    if target<q[0] or target>q[-1]:return dict(status='outside GT measured support',rate_percent=None,GT_bits_at_quality=None)
    exact=next((r['bits'] for r in base if r[metric+'_psnr']==target),None)
    f={'pchip':PchipInterpolator,'akima':Akima1DInterpolator}[method](q,b);f.extrapolate=False
    bits=float(exact) if exact is not None else float(10**f(target))
    return dict(status='raw nonmonotone rate diagnostic',rate_percent=100*(row['bits']/bits-1),GT_bits_at_quality=bits,
        warning='GT rate is nonmonotone; all measured knots retained; strict legacy curve invalid')

def score(base,row):
    values={m:matched(base,row,m) for m in ('d1','d2')}
    return (max(r['rate_percent'] for r in values.values()),values) if all(r['rate_percent'] is not None for r in values.values()) else (None,values)

def curve(base,mine,metric,method):
    old=bd_rate([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],
        [r['bpp'] for r in mine],[r[metric+'_psnr'] for r in mine],method=method)
    if old['status']=='ok' or old.get('error')!='Nonmonotonic rate versus PSNR; not silently corrected':return old
    # 式・点・bitsは変えない。旧評価が拒否するraw曲線の積分は「診断」と明示する。
    try:
        x,a=knots(base,metric,'bpp');y,b=knots(mine,metric,'bpp');lo=max(x[0],y[0]);hi=min(x[-1],y[-1])
        if hi<=lo:raise ValueError('共通品質区間なし')
        f={'akima':Akima1DInterpolator,'pchip':PchipInterpolator}[method];p=f(x,a);q=f(y,b);p.extrapolate=False;q.extrapolate=False
        delta=float((q.integrate(lo,hi)-p.integrate(lo,hi))/(hi-lo))
        return dict(status='ok',strict_status='invalid',evaluation_class='all-nine raw nonmonotone diagnostic',
            bd_rate_percent=float(100*np.expm1(delta*np.log(10))),method=method,psnr_low=float(lo),psnr_high=float(hi),
            anchor_points=len(x),mine_points=len(y),warnings=[old['error'],'All knots retained; not claimed as strict legacy-valid BD'],
            mean_log10_rate_delta=delta)
    except ValueError as error:return dict(old,raw_diagnostic_error=str(error))

def curves(base,mine):return {m:{method:curve(base,mine,m,method) for method in ('akima','pchip')} for m in ('d1','d2')}

def optimize(base,local,pools,max_sweeps=3):
    from experiments.native_rd_search.curve_choice import optimize as old_optimize
    strict=old_optimize(base,local,pools,max_sweeps)
    if strict['status']=='ok':return strict
    def value(rows):
        values=curves(base,rows)
        return max(v['bd_rate_percent'] for by in values.values() for v in by.values()) if all(v['status']=='ok' for by in values.values() for v in by.values()) else math.inf
    current=list(local);before=curves(base,current);best=value(current);trace=[]
    if not math.isfinite(best):return strict
    for sweep in range(max_sweeps):
        changed=False
        for i in range(1,len(base)-1):
            for candidate in pools[i]:
                cost=score(base,candidate)[0]
                if cost is None or cost>0:continue
                proposal=list(current);proposal[i]=candidate;v=value(proposal)
                if v<best:trace.append(dict(sweep=sweep,index=i,before=best,after=v));current=proposal;best=v;changed=True
        if not changed:break
    after=curves(base,current)
    for m in ('d1','d2'):
        for method in ('akima','pchip'):
            if any(before[m][method][key]!=after[m][method][key] for key in ('psnr_low','psnr_high')):raise RuntimeError('積分区間が変化')
    return dict(status='ok',mine=current,before=before,BD=after,trace=trace,evaluation_class='raw nonmonotone diagnostic, strict legacy invalid')
