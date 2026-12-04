"""解析積分とは独立の適応数値積分で、最終BD-rateと物理bit数を再検算する。"""
import argparse
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
from scipy.integrate import quad
from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
from experiments.native_rd_search.pilot import load
from utils.bdrate.io import save_json


def integrate(base,mine,metric,method,use_bits):
    key='bits'if use_bits else'bpp';interpolator={'akima':Akima1DInterpolator,'pchip':PchipInterpolator}[method]
    aq=np.array([r[metric+'_psnr']for r in base]);bq=np.array([r[metric+'_psnr']for r in mine])
    ar=np.log10([r[key]for r in base]);br=np.log10([r[key]for r in mine])
    ai=np.argsort(aq);bi=np.argsort(bq);aq,ar=aq[ai],ar[ai];bq,br=bq[bi],br[bi]
    if len(aq)!=9 or len(bq)!=9 or np.any(np.diff(aq)<=0)or np.any(np.diff(bq)<=0):raise ValueError('9点/PSNR条件違反')
    if not all(np.isfinite(x).all()for x in(aq,ar,bq,br)):raise ValueError('有限値でない')
    low=max(aq[0],bq[0]);high=min(aq[-1],bq[-1])
    a,b=interpolator(aq,ar),interpolator(bq,br)
    knots=np.unique(np.r_[aq[(aq>low)&(aq<high)],bq[(bq>low)&(bq<high)]])
    integral,error=quad(lambda q:float(b(q)-a(q)),low,high,points=knots,epsabs=1e-12,epsrel=1e-10,limit=200)
    return float(np.expm1(integral/(high-low)*np.log(10))*100),error


def main(a):
    rows=[]
    for root in a.roots:
        completed=load(root/'final_completed.json')
        for case in completed['cases']:
            base,mine=case['baseline'],case['mine']
            for b,r in zip(base,mine):
                actual=r['actual'];bits=8*sum(Path(p).stat().st_size for p in actual['streams'])
                if bits!=r['bits']:raise ValueError('最終stream総bits不一致')
                denominator=int(round(b['bits']/b['bpp']))
                if not np.isclose(r['bpp'],bits/denominator,rtol=1e-14,atol=0):raise ValueError('Original GT分母不一致')
            for metric in('d1','d2'):
                for method in('akima','pchip'):
                    numerical,error=integrate(base,mine,metric,method,False)
                    bits_based,_=integrate(base,mine,metric,method,True)
                    recorded=case['BD_RDO'][metric][method]['bd_rate_percent']
                    if abs(numerical-recorded)>1e-7 or abs(numerical-bits_based)>1e-7:raise ValueError('独立BD検算が不一致')
                    rows.append(dict(cloud=Path(case['source']).stem,metric=metric,method=method,
                        recorded=recorded,quadrature=numerical,absolute_delta=abs(numerical-recorded),
                        bits_vs_bpp_delta=abs(numerical-bits_based),quad_error_bound=error,points=9))
    save_json(a.output,dict(passed=True,rows=rows,max_BD_absolute_delta=max(r['absolute_delta']for r in rows),
        method='SciPy piecewise polynomial integralとの照合に、区間分割quad適応積分を使用。bits/bpp両方も独立照合。'))
    print('Independent integration passed',len(rows),'curves; max delta',max(r['absolute_delta']for r in rows))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    main(p.parse_args())
