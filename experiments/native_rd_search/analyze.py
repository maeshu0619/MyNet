"""完了した全9点の実測だけを集計し、CSV/Excel/RD図へ保存する。"""
import argparse
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments.native_rd_search.pilot import load,score,header
from experiments.route6_diagnosis.run import curves
from utils.bdrate.curves import bd_rate
from utils.bdrate.io import save_json


def main(a):
    a.output.mkdir(parents=True,exist_ok=False);rd=[];bd=[];cases=[];timings=[]
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for root in a.roots:
        completed=load(root/('final_completed.json'if a.curve_rdo else'completed.json'));protocol=load(root/'protocol.json');split=protocol['split']
        for case in completed['cases']:
            cloud=Path(case['source']).stem;base=case['baseline']
            label='Curve_RDO'if a.curve_rdo else('Hybrid_RDO'if 'coarse'in protocol['rule']else'Count_RDO')
            methods=dict(NoEdit=base,Prune100=case['Prune100']);methods[label]=case['mine']
            if any(len(rows)!=9 for rows in methods.values()):raise ValueError('9点未完了を集計しない')
            all_q={m:(max(min(r[m+'_psnr']for r in rows)for rows in methods.values()),
                          min(max(r[m+'_psnr']for r in rows)for rows in methods.values()))for m in ('d1','d2')}
            for name,points in methods.items():
                values=curves(base,points);cases.append(dict(split=split,cloud=cloud,method=name,BD=values))
                for m in ('d1','d2'):
                    for interpolation,v in values[m].items():
                        fixed=bd_rate([r['bpp']for r in base],[r[m+'_psnr']for r in base],
                            [r['bpp']for r in points],[r[m+'_psnr']for r in points],method=interpolation,interval=all_q[m])
                        bd.append(dict(v,split=split,cloud=cloud,method=name,metric=m,interpolation=interpolation,
                            comparison_common_BD=fixed.get('bd_rate_percent'),comparison_common_interval=all_q[m]))
                for b,row in zip(base,points):
                    if b['voxel_size']!=row['voxel_size']:raise ValueError('量子化条件不一致')
                    worst,matched=score(base,row);actual=row.get('actual',{})
                    streams=actual.get('streams',[])
                    if streams:
                        bits=8*sum(Path(p).stat().st_size for p in streams)
                        if bits!=row['bits']:raise ValueError('保存physical streamとbitsが不一致')
                        h=header(streams[1])
                        if h['voxel']!=row['voxel_size']:raise ValueError('serializeしたscaleが不一致')
                    else:h=dict(counts=[None,None])
                    decoded_points=None
                    if actual.get('decoded_path'):
                        with Path(actual['decoded_path']).open('rb')as handle:
                            for _ in range(100):
                                line=handle.readline().decode('ascii').strip()
                                if line.startswith('element vertex '):decoded_points=int(line.split()[-1])
                                if line=='end_header':break
                    original_points=int(round(b['bits']/b['bpp']))
                    if not np.isclose(row['bpp'],row['bits']/original_points,rtol=1e-14,atol=0):
                        raise ValueError('bpp分母がOriginal GT点数と不一致')
                    record=dict(split=split,cloud=cloud,method=name,voxel_size=row['voxel_size'],
                        GT_bits=b['bits'],bits=row['bits'],bpp=row['bpp'],
                        C_percent=100*(row['bits']/b['bits']-1),D1_GT=b['d1_psnr'],D2_GT=b['d2_psnr'],
                        D1=row['d1_psnr'],D2=row['d2_psnr'],D1_delta=row['d1_psnr']-b['d1_psnr'],D2_delta=row['d2_psnr']-b['d2_psnr'],
                        Original_points=original_points,MINE_input_points=h['counts'][0],decoded_points=decoded_points,
                        N0=h['counts'][0],N1=h['counts'][1],ratio0=row.get('ratio0'),ratio1=row.get('ratio1'),
                        selected=row.get('method',name),worst_matched_percent=worst,
                        D1_matched=matched['d1']['rate_percent'],D2_matched=matched['d2']['rate_percent'],
                        D1_matched_status=matched['d1']['status'],D2_matched_status=matched['d2']['status'],
                        edit_CD=row.get('edit_CD'),CD_original=row.get('CD'),
                        direct_equals_Actual=row.get('direct_equals_Actual'),
                        main_bits=actual.get('sopa_main_bits'),wrapper_bits=actual.get('wrapper_bits'),
                        SLNE_bits=actual.get('slne_side_bits'),streams=streams,
                        search_seconds=row.get('encoder_search_seconds'),direct_candidates=row.get('direct_candidates'),
                        actual_finalists=row.get('actual_finalists'),structure=row.get('structure_from_GT'),
                        extra_candidate_ID_bits=0,decoder='Native main +既存584bit side +固定Native重みのみ')
                    rd.append(record)
            timings.append(dict(split=split,cloud=cloud,seconds=case['seconds'],**completed['counts']))
            fig,axes=plt.subplots(1,2,figsize=(12,4),layout='constrained')
            for m,ax in zip(('d1','d2'),axes):
                from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
                from utils.bdrate.curves import prepare_curve
                for name,rows in methods.items():
                    q=np.array([r[m+'_psnr']for r in rows]);rate=np.array([r['bpp']for r in rows])
                    marks=ax.plot(q,rate,'o',label=name);color=marks[0].get_color()
                    try:
                        x,y,_=prepare_curve(rate,q);samples=np.linspace(x[0],x[-1],500)
                        ax.plot(samples,10**Akima1DInterpolator(x,y)(samples),color=color,linewidth=1.3)
                        ax.plot(samples,10**PchipInterpolator(x,y)(samples),color=color,linestyle='--',linewidth=.8,alpha=.7)
                    except ValueError:pass
                ax.axvspan(*all_q[m],alpha=.04,color='gray')
                ax.set_xlabel(m.upper()+' PSNR [dB]');ax.set_ylabel('Physical bits / Original GT point');ax.legend();ax.grid(alpha=.2)
            fig.suptitle(split+' / '+cloud+' (solid: Akima; dashed: PCHIP)');fig.savefig(a.output/(split+'_'+cloud+'_RD.png'),dpi=180);plt.close(fig)
    bdf=pd.DataFrame(bd);rdf=pd.DataFrame(rd);tdf=pd.DataFrame(timings)
    average=bdf.groupby(['split','method','metric','interpolation']).agg(
        BD_percent=('bd_rate_percent','mean'),frames=('cloud','nunique'),common_range_BD=('comparison_common_BD','mean')).reset_index()
    for r in average.itertuples():
        selected=bdf[(bdf.split==r.split)&(bdf.method==r.method)&(bdf.metric==r.metric)&(bdf.interpolation==r.interpolation)]
        if(selected.status!='ok').any():average.loc[r.Index,'BD_percent']=None
    expected={'validation':2,'test':4}
    if any(r.frames!=expected[r.split]for r in average.itertuples()):raise ValueError('必要全frameが未完了。部分平均を最終結果にしない。')
    for name,frame in [('RD_points',rdf),('BD_details',bdf),('Average',average),('Timing',tdf)]:
        frame=frame.copy()
        for c in frame:
            if frame[c].map(lambda v:isinstance(v,(dict,list,tuple))).any():
                frame[c]=frame[c].map(lambda v:json.dumps(v,ensure_ascii=False)if isinstance(v,(dict,list,tuple))else v)
        frame.to_csv(a.output/(name+'.csv'),index=False)
    with pd.ExcelWriter(a.output/'results.xlsx',engine='openpyxl')as writer:
        for name in ('Average','RD_points','BD_details','Timing'):
            pd.read_csv(a.output/(name+'.csv')).to_excel(writer,sheet_name=name,index=False)
    save_json(a.output/'results.json',dict(average=average.to_dict('records'),cases=cases,
        metric='Original GT MPEG v0.13.4, peak1023, KNN16+MST float32 GT normals; not official CTC normals',
        evaluation='全9点。Akima主/PCHIP補助。全方式共通品質区間での追加比較も記録。外挿なし。',
        scope='Encoder RDO性能。Network単独/学習で獲得した性能とは区別。'))
    print(average.to_string(index=False))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--roots',nargs='+',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--curve-rdo',action='store_true')
    main(p.parse_args())
