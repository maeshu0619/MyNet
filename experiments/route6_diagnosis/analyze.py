"""固定Prune比較とValidation有限Oracleを集計。Testを設定選択へ使用しない。"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator,Akima1DInterpolator
from utils.bdrate.curves import bd_rate,prepare_curve
from utils.bdrate.io import save_json
from experiments.route6_diagnosis.oracle import enumerate_oracle
from experiments.route6_diagnosis.run import PREVIOUS,curves


def load(p):return json.loads(Path(p).read_text())


def matched(base,row,metric,method):
    x,y,_=prepare_curve([r['bits']for r in base],[r[metric+'_psnr']for r in base]);q=row[metric+'_psnr']
    if q<x[0]or q>x[-1]:return dict(status='outside GT measured support',rate_percent=None,GT_bits_at_quality=None)
    # 同じ測定knotではlog/exp往復の丸め誤差を作らず、元の整数bitsを直接使う。
    exact=next((r['bits']for r in base if r[metric+'_psnr']==q),None)
    function=PchipInterpolator(x,y,extrapolate=False)if method=='pchip'else Akima1DInterpolator(x,y)
    rate=float(exact)if exact is not None else float(10**function(q))
    return dict(status='ok',rate_percent=100*(row['bits']/rate-1),GT_bits_at_quality=rate)


def main():
    p=argparse.ArgumentParser();p.add_argument('--actual',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--validation-only',action='store_true');a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    reports={name:load(PREVIOUS/(name+'.json'))for name in ['validation_final','validation_reference_all','test_final']}
    groups=[];rd=[];bd=[];oracle_rows=[];optima={}
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for split in ['validation']if a.validation_only else ['validation','test']:
        for case in reports['validation_final'if split=='validation'else'test_final']['results']:
            source=Path(case['source']);base=case['baseline'];new=a.actual/split/source.stem/'curve.json'
            if not new.exists():raise RuntimeError('Prune全9点が未完了: '+str(new))
            prune=load(new);candidates=dict(NoEdit=base,Prune100=prune['mine'],Route6=case['mine'])
            if split=='validation':
                original=next(c for c in reports['validation_reference_all']['results']if c['source']==case['source'])
                candidates['All42']=original['mine']
            for name,points in candidates.items():
                if len(points)!=9 or [r['voxel_size']for r in points]!=[r['voxel_size']for r in base]:raise ValueError('9条件が不一致')
                values=curves(base,points);groups.append(dict(split=split,cloud=source.stem,method=name,BD=values))
                for metric in ['d1','d2']:
                    for interpolation,value in values[metric].items():
                        bd.append(dict(value,split=split,cloud=source.stem,method=name,metric=metric,interpolation=interpolation))
                for b,row in zip(base,points):
                    record=dict(split=split,cloud=source.stem,method=name,voxel_size=row['voxel_size'],bits=row['bits'],bpp=row['bpp'],
                        GT_bits=b['bits'],Actual_C=100*(row['bits']/b['bits']-1),
                        d1_psnr=row['d1_psnr'],d2_psnr=row['d2_psnr'],GT_d1_psnr=b['d1_psnr'],GT_d2_psnr=b['d2_psnr'])
                    for metric in ['d1','d2']:
                        for interpolation in ['pchip','akima']:
                            v=matched(base,row,metric,interpolation)
                            for k,z in v.items():record[metric+'_'+interpolation+'_'+k]=z
                    rd.append(record)
            if split=='validation':
                result=enumerate_oracle(base,candidates);optima[source.stem]=result
                save_json(a.output/(source.stem+'_oracle.json'),result)
                for interpolation,r in result['methods'].items():
                    for criterion,best in r['best'].items():
                        oracle_rows.append(dict(cloud=source.stem,interpolation=interpolation,criterion=criterion,
                            valid_combinations=r['valid_combinations'],total=result['total_combinations'],
                            D1_fixed=best['fixed_BD'][0],D2_fixed=best['fixed_BD'][1],
                            D1_standard=best['standard_BD'][0],D2_standard=best['standard_BD'][1],choices=best['choices']))
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            for metric,ax in zip(['d1','d2'],axes):
                for name,points in candidates.items():ax.plot([r[metric+'_psnr']for r in points],[r['bpp']for r in points],'o-',label=name)
                ax.set_xlabel(metric.upper()+' PSNR (dB)');ax.set_ylabel('physical bits / Original GT point');ax.legend();ax.grid(alpha=.2)
            fig.suptitle(split+' / '+source.stem);fig.savefig(a.output/(split+'_'+source.stem+'.png'),dpi=160);plt.close(fig)
    bdf=pd.DataFrame(bd);rdf=pd.DataFrame(rd);orf=pd.DataFrame(oracle_rows)
    averages=bdf.groupby(['split','method','metric','interpolation']).bd_rate_percent.mean().reset_index()
    if (bdf.status!='ok').any():
        # 不成立を落とした平均を有効な全体結果に見せない。
        for row in averages.itertuples():
            selected=bdf[(bdf.split==row.split)&(bdf.method==row.method)&(bdf.metric==row.metric)&(bdf.interpolation==row.interpolation)]
            if (selected.status!='ok').any():averages.loc[row.Index,'bd_rate_percent']=None
    save_json(a.output/'results.json',dict(averages=averages.to_dict('records'),cases=groups,
        oracle_role='Validation-only exhaustive4^9 finite diagnostic; no encoder implementation and no Test tuning',
        den6_eligibility='No matching Validation frames/physical-stream protocol found in existing den6 audit; not treated as42.pth/legacy'))
    for name,data in [('RD_points',rdf),('BD',bdf),('averages',averages),('Oracle',orf)]:
        data.to_csv(a.output/(name+'.csv'),index=False)
    with pd.ExcelWriter(a.output/'results.xlsx',engine='openpyxl')as writer:
        for name,data in [('Average BD',averages),('BD intervals and warnings',bdf),('Actual RD points',rdf),('Validation Oracle',orf)]:
            data=data.copy()
            for c in data:
                if data[c].map(lambda v:isinstance(v,(dict,list))).any():data[c]=data[c].map(lambda v:json.dumps(v)if isinstance(v,(dict,list))else v)
            data.to_excel(writer,sheet_name=name,index=False)
    print(averages.to_string(index=False))


if __name__=='__main__':main()
