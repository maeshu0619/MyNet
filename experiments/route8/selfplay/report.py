"""実測学習曲線、全9点、旧方式、未達要因を加工せず保存する。"""
import json
from pathlib import Path
import pandas as pd
import numpy as np
from utils.bdrate.io import sha256,save_json
from experiments.route8.selfplay.learning import restore
from experiments.route8.evaluate import aggregate
from experiments.route8.report import independent

def decoder_check(root):
    from experiments.route8.recovery import ResumableWorker
    from utils.bdrate.io import read_vertices
    import time
    root=Path(root);out=root/'independent_decoder';out.mkdir(exist_ok=True)
    if(out/'results.json').exists():return json.loads((out/'results.json').read_text())
    worker=ResumableWorker(out/('worker_'+str(time.time_ns())));seen=set();rows=[]
    try:
        for p in sorted((root/'evaluations/test').glob('*/completed.json')):
            d=json.loads(p.read_text());ds=d['entry']['dataset']
            if ds in seen:continue
            seen.add(ds);a=d['methods']['Self_Network'][4]['actual']
            result=worker.request('profile',out/ds,main=a['streams'][0],side=a['streams'][1])
            same=np.array_equal(np.unique(read_vertices(a['decoded_path'])[0],axis=0),np.unique(read_vertices(result['decoded_path'])[0],axis=0))
            if not same:raise RuntimeError('独立Decoderの座標集合が不一致')
            rows.append(dict(dataset=ds,exact_decoded_set=True,GT_required=False,Policy_required=False,
                bits=8*sum(Path(s).stat().st_size for s in a['streams']),seconds=result['seconds']))
    finally:worker.close()
    save_json(out/'results.json',rows);return rows

def report(root):
    root=Path(root);out=root/'report';out.mkdir(exist_ok=True);config=json.loads((root/'protocol.json').read_text())
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    changed=[p for p,h in json.loads((root/'protected.json').read_text()).items() if sha256(p)!=h]
    if changed:raise RuntimeError('保護対象が変化: '+str(changed))
    history=[];actions=[];bd=[];rd=[];checks=[];novel=[]
    for p in sorted((root/'training').glob('*/history.jsonl')):
        values=[json.loads(s) for s in p.read_text().splitlines()];series=[]
        for d in values:
            row=dict(run=p.parent.name,**d['metric']);history.append(row);series.append(row)
            for r in d['rollouts']:
                for index,a in enumerate(r['actions']):
                    if index and a['action']['family'] in ('Add','Prune','Swap','FineAdd','FinePrune') and a['reward_after']>a['reward_before']:
                        previous=r['actions'][index-1]
                        novel.append(dict(run=p.parent.name,update=row['update'],source=r['source'],voxel=r['voxel'],family=a['action']['family'],
                            local_reward_gain=a['reward_after']-a['reward_before'],bits_before=previous['bits'],bits_after=a['bits'],
                            D1_change=a['d1_psnr']-previous['d1_psnr'],D2_change=a['d2_psnr']-previous['d2_psnr'],
                            before_outside=previous['reward']['outside_support'],after_outside=a['reward']['outside_support'],
                            scope='on-policy prefix diagnostic, not causal isolated gain or Test BD-rate',action=a['action']))
                    actions.append(dict(run=p.parent.name,update=row['update'],dataset=r['dataset'],source=r['source'],voxel=r['voxel'],
                    family=a['action']['family'],reward_before=a['reward_before'],reward_after=a['reward_after'],
                    **{k:a[k] for k in ('bits','Actual_compression_percent','d1_psnr','d2_psnr','entropy','probability','invalid')},
                    Add=0 if a['action']['family']=='Stop' else a['operations'].get('Add',0),
                    Prune=0 if a['action']['family']=='Stop' else a['operations'].get('Prune',0),outside_support=a['reward']['outside_support']))
        f=pd.DataFrame(series)
        if len(f):
            fig,axs=plt.subplots(2,3,figsize=(12,6))
            for ax,col in zip(axs.flat,['Actor_loss','Critic_loss','Actual_compression_percent','reward','gradient_l2','clipped']):
                ax.plot(f['update'],f[col]);ax.set_title(col);ax.set_xlabel('optimizer update')
            fig.tight_layout();fig.savefig(out/(p.parent.name+'_learning.png'));plt.close(fig)
    summaries=[]
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        for row in json.loads(p.read_text()):summaries.append(dict(scope=p.parent.name,**row))
    if(root/'controls/summary.json').exists():
        for row in json.loads((root/'controls/summary.json').read_text()):summaries.append(dict(scope='test_controls',**row))
    for parent in [root/'evaluations',root/'controls']:
        for p in sorted(parent.glob('*/*/completed.json') if parent.name=='evaluations' else parent.glob('*/completed.json')):
            d=json.loads(p.read_text());scope=p.parent.parent.name if parent.name=='evaluations' else 'test_controls';base=d['baseline']
            for name,rows in d['methods'].items():
                if len(rows)!=9:raise RuntimeError('全9点でない評価')
                for r,b in zip(rows,base):
                    bits=8*sum(Path(s).stat().st_size for s in r['actual']['streams'])
                    if bits!=r['bits']:raise RuntimeError('物理総bitsが不一致')
                    rd.append(dict(scope=scope,dataset=d['entry']['dataset'],cloud=d['entry']['id'],method=name,voxel=r['voxel_size'],
                        bits=bits,bpp=bits/d['entry']['points'],Actual_compression_percent=100*(bits/b['bits']-1),
                        d1_psnr=r['d1_psnr'],d2_psnr=r['d2_psnr']))
                for metric,methods in d['BD'][name].items():
                    for method,v in methods.items():
                        bd.append(dict(v,scope=scope,cloud=d['entry']['id'],dataset=d['entry']['dataset'],method=name,metric=metric,interpolator=method))
                        checks.append(dict(independent(base,rows,metric,method,v),scope=scope,method=name,metric=metric,interpolator=method))
            if scope in ('test','test_controls'):
                fig,axs=plt.subplots(1,2,figsize=(11,4))
                for ax,m in zip(axs,['d1','d2']):
                    ax.plot([r['bpp'] for r in base],[r[m+'_psnr'] for r in base],'.-',label='GT')
                    for name,rows in d['methods'].items():ax.plot([r['bpp'] for r in rows],[r[m+'_psnr'] for r in rows],'.-',label=name)
                    ax.set(xlabel='bits / Original GT points',ylabel=m+' PSNR [dB]');ax.legend(fontsize=7)
                fig.tight_layout();fig.savefig(out/(scope+'_'+d['entry']['id']+'.png'));plt.close(fig)
    decoding=decoder_check(root) if(root/'evaluations/test/summary.json').exists() else []
    native=[]
    for p in root.rglob('result.json'):
        if any(s in p.parts for s in ('prototype_source','source_before')):continue
        try:d=json.loads(p.read_text())
        except (ValueError,OSError):continue
        if 'native_weight_sha256' in d:native.append(dict(path=str(p),encodes=d.get('encode_count',0),seconds=d.get('seconds'),peak_CPU_MiB=d.get('process_lifetime_peak_CPU_MiB')))
    union=[]
    if(root/'union_actual.json').exists():
        for d in json.loads((root/'union_actual.json').read_text()):
            a,b=d['results']['novel'],d['results']['union']
            union.append(dict(source=d['source'],dataset=d['dataset'],voxel=d['voxel'],novel_reward=a['reward'],union_reward=b['reward'],
                reward_gain=b['reward']-a['reward'],novel_bits=a['row']['bits'],union_bits=b['row']['bits'],
                D1_change=b['row']['d1_psnr']-a['row']['d1_psnr'],D2_change=b['row']['d2_psnr']-a['row']['d2_psnr'],
                scope='Validation root-only Actual; not full-curve BD-rate',adopted=False))
    frames={k:pd.DataFrame(v) for k,v in dict(Training=history,Actions=actions,Novel_prefix=novel,RD=rd,BD_frames=bd,BD_datasets=summaries,Integral=checks,Decoder=decoding,Native_cost=native,Count_union=union).items()}
    for k,f in frames.items():f.to_csv(out/(k+'.csv'),index=False)
    with pd.ExcelWriter(out/'results.xlsx') as w:
        for k,f in frames.items():f.to_excel(w,sheet_name=k,index=False)
    selected=root/'best_trained_policy.pth' if(root/'best_trained_policy.pth').exists() else root/'best_policy.pth'
    model,cp=restore(selected);s=frames['BD_datasets'];target=s[(s.scope=='test')&(s.dataset=='8i')&(s.interpolator=='akima')]
    achieved=len(target)==2 and target.BD_percent.notna().all() and(target.BD_percent<=-5).all() and(target.strict_legacy_status=='ok').all()
    text='Route8 Actual RD自己探索 最終報告\n================================\n'
    text+='両D1/D2 −5%: '+('達成' if achieved else '未達または未評価')+'\n'
    text+='採用checkpointのActual方策更新数: '+str(cp['step'])+'。step0なら、更新モデルが初期Valを上回らなかった結果であり学習成功とは呼ばない。\n'
    if(root/'trained_selection.json').exists():
        decision=json.loads((root/'trained_selection.json').read_text())
        text+='更新済み最良モデルの初期Policy超え（固定Val）: '+str(decision['beats_initial'])+'。初期に劣る場合も更新済みモデルの実性能を隠さずTestし、初期モデルはseed_testで別に評価する。\n'
    text+='\n構成: 凍結42 Prune/Native構造観測 → 共同Count/Family/具体X2位置score → 最大3行動 → 合法X0 → Actual stream/SR → MPEG → score-function更新\n'
    text+='総Policyパラメータ '+str(sum(p.numel() for p in model.parameters()))+'。旧Count重みは初期化のみ。教師ラベルのKL/CEは新経路で一切計算しない。\n'
    text+='R=-max_m ln(B/B_GT(q_m))。範囲外は観測端点rate+品質範囲違反/spanで罰する。外挿なし。\n'
    text+='Actor=-sum_t[(R_final-R_prefix_t-V(s_t)).detach()*log pi(a_t|s_t)] - 1e-4 H。prefix方式はV=0。\n'
    text+='Family→具体候補の混合Categorical両方のlog probabilityを足す。候補生成hashと方策確率は区別する。\n'
    text+='現在Policyで採った軌跡のみ1回更新。過去教師をon-policyと偽らない。実Codec/整数編集にpathwise勾配はない。\n'
    text+='Vは選択前の状態だけを入力し、Actorとoptimizerを分離。現在行動依存Qを無補正baselineにしない。\n'
    text+='最大3行動の各prefix Actual報酬をbaselineに使用し、選択数で任意に勾配を縮小しない。\n'
    text+='入力/追加条件を±6へ有界化。初期比較と旧蒸留モデルを同一Forwardとして偽装しない。\n'
    text+='\n最終同条件Test (Akima; 外部strict-invalidはraw診断):\n'+s[(s.scope.isin(['test','seed_test','test_controls']))&(s.interpolator=='akima')].to_string(index=False)+'\n'
    if len(frames['Actions']):
        a=frames['Actions'];text+='\n学習中の行動分布:\n'+a.groupby(['run','family']).size().to_string()+'\n'
        text+='\n学習中の実測:\n'+a.groupby('run')[['reward_after','Actual_compression_percent','invalid','outside_support']].mean().to_string()+'\n'
        text+='clip率:\n'+frames['Training'].groupby('run').clipped.mean().to_string()+'\n'
        text+='\n新しい構造編集の正のprefix差分: '+str(len(novel))+'件。支持範囲外/相互作用も記録し、通常推論の成果や因果的改善量とは混同しない。\n'
        text+='更新時間・新規encode（方式間cache共有のためcold速度比較ではない）:\n'+frames['Training'].groupby('run')[['seconds','new_Actual_encodes']].sum().to_string()+'\n'
    if(root/'baseline_comparison.json').exists():
        text+='prefix/critic短期比較はbaseline_comparison.json。小標本ではActual Valが同値、baselineの分散低下も未確認のためprefixを採用。\n'
    text+='独立Decoder一致件数: '+str(len(decoding))+'。詳細はDecoder sheet。\n'
    if union:
        text+='Count候補unionの追加Actual診断はCount_union sheet。代表3点のroot-only評価で、8i平均局所報酬は改善せず不採用。教師labelを学習に加えた実験ではない。\n'
    text+='\n限界: 8iは同系列frame holdout。外部データも既存ローカル分割。全過去履歴/Native事前学習の非露出は保証しない。\n'
    text+='Original GTのKNN16+MST法線。公式CTC法線ではない。総物理bitsには73byte sideを含む。\n'
    text+='Network単独はGT品質の候補再選択なし。ただし中間状態のNative符号化/SR観測を使うため、1回だけのCodec呼出しとは呼ばない。\n'
    text+='推論: python -B -m experiments.route8.selfplay.infer --checkpoint '+str(selected)+' --input UNKNOWN.ply --voxel-size 2 --peak 1023 --output NEW_OUTPUT\n'
    text+='学習/再開: python -B train.py --test_route 8 --run-root '+str(root)+'\n'
    text+='旧蒸留: python -B train.py --test_route 8 --route8-mode legacy\n'
    text+='保護対象hash照合合格。旧checkpoint/Route1〜7/Nativeは変更していない。\n'
    (out/'REPORT.txt').write_text(text)
    if not(out/'conclusion.json').exists():save_json(out/'conclusion.json',dict(both_minus5=bool(achieved),selected_policy_updates=cp['step'],protected_files=len(json.loads((root/'protected.json').read_text()))))
    print(text,flush=True)
