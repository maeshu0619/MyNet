"""実streamと全9点を監査し、Network/Hybrid/Teacherを分けて集計する。"""
from pathlib import Path
import json
import shutil
import subprocess
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from experiments.native_rd_search.pilot import load,score,header
from experiments.route6_diagnosis.run import curves
from experiments.native_rd_search.verify_results import integrate
from utils.bdrate.io import save_json,sha256
from utils.bdrate.curves import bd_rate


def report(root):
    root=Path(root);out=root/'final_report';out.mkdir(exist_ok=False)
    selections=load(root/'selected.json');selection=selections['selected'];hybrid_selection=selections['hybrid_selected']
    from experiments.route7_distill.evaluate import merge_modes
    validation=load(selection['evaluation'])
    if selection['evaluation']!=hybrid_selection['evaluation']:validation=merge_modes(validation,load(hybrid_selection['evaluation']))
    sources=[('validation',validation)]
    sources += [('test',load(root/'test_evaluation'/('test_%02d'%i)/'completed.json')) for i in range(4)]
    rd=[];bd=[];timing=[];checks=[];manifest=[]
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    for split,result in sources:
        for case in result['cases']:
            base=case['baseline'];cloud=Path(case['source']).stem
            methods=dict(NoEdit=base,Prune100=case['Prune100'],Teacher=case['Teacher'],Network=case['Network'],Hybrid=case['Hybrid'])
            intervals={m:(max(min(r[m+'_psnr'] for r in rows) for rows in methods.values()),
                          min(max(r[m+'_psnr'] for r in rows) for rows in methods.values())) for m in ('d1','d2')}
            fig,axs=plt.subplots(1,2,figsize=(12,4))
            for name,rows in methods.items():
                if len(rows)!=9 or [r['voxel_size'] for r in rows]!=[r['voxel_size'] for r in base]:raise ValueError('全9点または順序違反')
                values=curves(base,rows)
                for metric in ('d1','d2'):
                    for interpolation,v in values[metric].items():
                        numerical,error=integrate(base,rows,metric,interpolation,False)
                        if v['status']!='ok' or abs(numerical-v['bd_rate_percent'])>1e-7:raise ValueError('独立BD検算失敗')
                        common=bd_rate([r['bpp'] for r in base],[r[metric+'_psnr'] for r in base],
                            [r['bpp'] for r in rows],[r[metric+'_psnr'] for r in rows],method=interpolation,interval=intervals[metric])
                        bd.append(dict(v,split=split,cloud=cloud,method=name,metric=metric,interpolation=interpolation,
                            all_method_common_BD=common.get('bd_rate_percent'),all_method_common_interval=intervals[metric]))
                        checks.append(abs(numerical-v['bd_rate_percent']))
                for b,r in zip(base,rows):
                    physical=8*sum(Path(p).stat().st_size for p in r['actual']['streams'])
                    n=round(b['bits']/b['bpp'])
                    if physical!=r['bits'] or not np.isclose(r['bpp'],physical/n,rtol=1e-14,atol=0):raise ValueError('物理bits/Original分母不一致')
                    h=header(r['actual']['streams'][1])
                    if h['voxel']!=b['voxel_size']:raise ValueError('復元scale不一致')
                    worst,matched=score(base,r)
                    reference=next(p for p in case['Prune100'] if p['voxel_size']==b['voxel_size'])
                    ref_counts=header(reference['actual']['streams'][1])['counts']
                    row=dict(split=split,cloud=cloud,method=name,voxel_size=b['voxel_size'],bits=physical,bpp=r['bpp'],GT_bits=b['bits'],
                        Original_points=n,N0=h['counts'][0],N1=h['counts'][1],
                        Prune_N0=ref_counts[0],Prune_N1=ref_counts[1],ratio0=h['counts'][0]/ref_counts[0],ratio1=h['counts'][1]/ref_counts[1],
                        C_percent=100*(physical/b['bits']-1),d1_psnr=r['d1_psnr'],d2_psnr=r['d2_psnr'],
                        d1_delta=r['d1_psnr']-b['d1_psnr'],d2_delta=r['d2_psnr']-b['d2_psnr'],
                        d1_matched=matched['d1']['rate_percent'],d2_matched=matched['d2']['rate_percent'],
                        worst_matched=worst,main_bits=r['actual'].get('sopa_main_bits'),side_bits=584,
                        streams=r['actual']['streams'],policy_choice=r.get('policy_choice'))
                    rd.append(row)
                    if split=='test' and name in ('Network','Hybrid'):
                        manifest.append(dict(row,decoded_path=r['actual']['decoded_path'],
                            stream_sha256={str(p):sha256(p) for p in r['actual']['streams']},extra_choice_bits=0,
                            decoder_requires_GT=False,decoder_requires_42_or_policy=False))
                for metric,ax in zip(('d1','d2'),axs):
                    q=np.array([r[metric+'_psnr'] for r in rows]);bpp=np.array([r['bpp'] for r in rows]);order=np.argsort(q)
                    ax.plot(q[order],bpp[order],'-o',markersize=3,label=name)
                    ax.set_xlabel(metric.upper()+' PSNR [dB]');ax.set_ylabel('physical bpp / Original GT');ax.grid(alpha=.2)
            for ax in axs:ax.legend(fontsize=8)
            fig.suptitle(split+' / '+cloud);fig.tight_layout();fig.savefig(out/(split+'_'+cloud+'_RD.png'),dpi=160);plt.close(fig)
        timing.append(dict(split=split,checkpoint=result['checkpoint'],evaluation_wall_excludes_shared_GT_Prune_setup=result['seconds'],new_encodes=result['new_encodes'],
            reused_Actual=result['reused_Actual'],policy_mean_seconds=np.mean([d['policy_seconds'] for d in result['decisions']]),
            input_feature_mean_seconds=np.mean([d['input_feature_seconds'] for d in result['decisions']])))
    rdf=pd.DataFrame(rd);bdf=pd.DataFrame(bd)
    distribution=rdf[(rdf.split=='test') & rdf.method.isin(['Network','Hybrid','Teacher','Prune100'])]
    fig,axs=plt.subplots(1,2,figsize=(10,3))
    for method,group in distribution.groupby('method'):
        for key,ax in zip(('ratio0','ratio1'),axs):
            average_counts=group.groupby('voxel_size')[key].mean()
            ax.plot(average_counts.index,average_counts.values,'-o',label=method);ax.set_xlabel('voxel size');ax.set_ylabel(key+' / Prune baseline')
            ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(out/'count_policy_distribution.png',dpi=160);plt.close(fig)
    average=bdf.groupby(['split','method','metric','interpolation']).agg(BD_percent=('bd_rate_percent','mean'),
        frames=('cloud','nunique'),common_interval_BD=('all_method_common_BD','mean')).reset_index()
    if any(r.frames!={'validation':2,'test':4}[r.split] for r in average.itertuples()):raise ValueError('必要frame未完了')
    def excel_frame(frame):
        frame=frame.copy()
        for column in frame:
            frame[column]=frame[column].map(lambda x:json.dumps(x,ensure_ascii=False) if isinstance(x,(dict,list,tuple)) else x)
        return frame
    frames=dict(Average=average,RD_points=rdf,BD_details=bdf,Timing=pd.DataFrame(timing))
    novel=load(root/'stage2_data/index.json');stage2=[]
    for r in novel['records']:
        a=r['action'];physical=r.get('row',{})
        stage2.append(dict(cloud=r['cloud'],voxel=r['voxel'],status=r['status'],n0=a['n0'],n1=a['n1'],
            ratio0=a['ratio0'],ratio1=a['ratio1'],bits=physical.get('bits'),D1=physical.get('d1_psnr'),D2=physical.get('d2_psnr'),
            teacher_best_screen_RD=r.get('teacher_best_RD_percent'),Actual_new_RD=r.get('new_RD_percent'),gain_pp=r.get('improvement_pp')))
    frames['Stage2_candidates']=pd.DataFrame(stage2)
    learned=[]
    for path in sorted(root.glob('stage*/*/summary.json')):
        s=load(path)
        for subset,key in [('train','train_teacher_metrics'),('validation','best_validation_teacher_labels')]:
            learned.append(dict(stage=path.parent.parent.name,loss=path.parent.name,subset=subset,**s[key]))
    frames['Distillation_metrics']=pd.DataFrame(learned)
    for path in sorted(root.glob('stage*/*/history.csv')):
        frames[(path.parent.parent.name+'_'+path.parent.name)[:31]]=pd.read_csv(path)
    for path in sorted(root.glob('stage*/*/batch_history.csv')):
        frames[(path.parent.parent.name+'_'+path.parent.name+'_raw')[:31]]=pd.read_csv(path)
    with pd.ExcelWriter(out/'results.xlsx',engine='openpyxl') as writer:
        for name,frame in frames.items():excel_frame(frame).to_excel(writer,sheet_name=name,index=False)
    for name,frame in list(frames.items())[:4]:excel_frame(frame).to_csv(out/(name+'.csv'),index=False)
    save_json(out/'manifest.json',dict(records=manifest,points=len(manifest),decoder='Native main+MYSP0001 side+Native weights。候補ID不要。'))
    # 新規実符号化は重複参照を除き、今回root内で作られた物理streamだけを数える。
    streams={}
    for p in root.rglob('result.json'):
        try:
            r=load(p)
            if r.get('streams') and 'bits' in r:streams[tuple(r['streams'])]=r['bits']
        except (ValueError,OSError):pass
    summary=dict(average=average.to_dict('records'),selection=selection,hybrid_selection=hybrid_selection,max_independent_BD_delta=max(checks),
        new_physical_encodes=len(streams),new_physical_bits=sum(streams.values()),
        scope='Networkと少数Actual RDOと35候補Teacherを分離。同系列frame holdout。公式CTC法線ではない。')
    save_json(out/'summary.json',summary)
    lines=['Route7 最終実測報告','===================',average.to_string(index=False),'',
        '構成: 凍結42.pth Prune100 -> 推論時構造特徴 -> 単一Count Policy -> 合法X0 Add/Prune -> Native main+584bit side。',
        'A Network: Policy最上位1候補。MPEGによる再選択なし。B Hybrid: Policy上位2候補と無編集/PruneをActual品質で比較し、端点固定3巡の9点協調選択。',
        'Teacher: 既存35候補+上位2Actual+9点協調RDO。Teacher品質値は入力特徴へ使用しない。',
        'Stage1: KLと最良候補CEを比較。Stage2: 訓練frameだけで教師格子外countを提案・Actual確認し教師あり再学習。',
        '過去行動をon-policy方策勾配に再利用していない。Native Codec/離散countを通常微分していない。',
        '最終checkpointは固定Validation全9点のD1/D2の悪いBDで選択。Test後の再調整なし。',
        'Train8/Validation2/Test4を品質参照前に固定。旧Test1308/1257/1707/0793などは教師訓練から除外。',
        '同じ4系列内のframe holdout。過去全利用歴/Native事前学習まで独立性を保証するものではない。',
        'Actual圧縮損失と教師あり損失と同品質レート差と9点BD-rateは別指標。',
        'Timingのevaluation wallは既存GT/Prune観測を再利用した評価process時間。cold Encoder全体の実測時間ではない。',
        'Policy単体・入力特徴抽出・新規Actual評価回数を別記。Teacherも実Actual確認は上位2候補なので、35回のentropy encodeを行う方式ではない。',
        '全9点、Original GT基準MPEG D1/D2、peak1023、KNN16+MST法線、物理main+side、bpp分母Original GT。',
        '主指標Akima、補助PCHIP。共通PSNR区間内で対数rate積分。外挿/点除外/PSNR許容幅なし。',
        '独立quad積分との差上限: '+str(max(checks))+' percentage points。',
        '新規実物理符号化回数（保存stream重複除外）: '+str(len(streams)),
        '既存RDOの−3.6573/−3.8039%は別Test frameの値。同条件比較は上表のTeacher列を用いる。','']
    for name in ('Network','Hybrid'):
        values=average[(average.split=='test')&(average.method==name)&(average.interpolation=='akima')]
        achieved=bool((values.BD_percent<=-5).all()) and len(values)==2
        lines.append(name+' D1/D2とも−5%以下: '+('達成' if achieved else '未達'))
        teacher=average[(average.split=='test')&(average.method=='Teacher')&(average.interpolation=='akima')]
        surpass=all(float(values[values.metric==m].BD_percent.iloc[0])<float(teacher[teacher.metric==m].BD_percent.iloc[0]) for m in ('d1','d2'))
        lines.append(name+' 同じTestのTeacherを両指標で改善: '+('確認' if surpass else '未確認'))
    lines+=['Stage2の局所改善候補数: '+str(novel['strictly_better_than_best_teacher_candidates']),
        'これはTeacher候補格子外の有限点診断。Teacherの全9点BD超えを意味しない。']
    lines+=['','Network checkpoint: '+selection['checkpoint'],'Hybrid checkpoint: '+hybrid_selection['checkpoint'],
        '再現: python train.py --test_route 7 --run-root '+str(root)+' --stage status',
        '設定を変更した新実験は別run-rootへ保存する。同じTestの再現は新しい未知Testとは呼ばない。']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    snapshot=out/'source_snapshot'
    for directory in ('models/route7','experiments/route7_distill'):
        target=snapshot/directory;target.mkdir(parents=True,exist_ok=True)
        for path in (ROOT/directory).iterdir():
            if path.is_file():shutil.copy2(path,target/path.name)
    (snapshot/'train_entry.diff').write_bytes(subprocess.check_output(['git','diff','--','train.py'],cwd=ROOT))
    shutil.copy2(root/'test_rule.json',snapshot/'test_rule.json')
    shutil.copy2(root/'split.json',snapshot/'split.json')
    print(average.to_string(index=False),flush=True)
