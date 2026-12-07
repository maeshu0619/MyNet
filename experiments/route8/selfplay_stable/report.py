"""生値・移動平均・正式九点Validationを分けて保存する。"""
import json
import os
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from utils.bdrate.io import sha256


def report(root):
    root=Path(root);out=root/'report';out.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR',str(root/'tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    protocol=json.loads((root/'protocol.json').read_text())
    selection_file=root/'combined_comparison.json' if (root/'combined_comparison.json').exists() else root/'comparison_done.json'
    decision=json.loads(selection_file.read_text())
    metrics=[];actions=[];bd=[];points=[];integrals=[];curvesets=[];native_audit=[];prune_cache={}
    sources={r['entry']['source']:r for r in protocol['train']+protocol['validation']}
    def audit_native(group,run):
        if run['actions'][0]['action']['family']!='Count':return
        key=(run['source'],run['voxel'])
        if key not in prune_cache:
            rec=sources[run['source']]
            path=Path(rec['folder'])/'results'/rec['entry']['id']/str(run['voxel'])/'prune/row.json'
            prune_cache[key]=json.loads(path.read_text())
        before=prune_cache[key]['actual'];after=run['root_result']['actual']
        a,b=Path(before['streams'][0]),Path(after['streams'][0]);x,y=before.get('low'),after.get('low')
        native_audit.append(dict(group=group,source=run['source'],voxel=run['voxel'],
            Prune_main_bits=8*a.stat().st_size,Root_main_bits=8*b.stat().st_size,
            main_stream_byte_exact=sha256(a)==sha256(b),
            ordered_X2_file_exact=sha256(x)==sha256(y) if x and y else None,
            root_ratio0=run['actions'][0]['action']['ratio0'],root_ratio1=run['actions'][0]['action']['ratio1']))
    for p in sorted((root/'training').glob('*/history.jsonl')):
        for line in p.read_text().splitlines():
            d=json.loads(line);m=dict(run=p.parent.name,**d['metric'])
            m['root_KL_online_measured']=m.get('root_KL_measured',bool(m['config'].get('guard')))
            if not m['root_KL_online_measured']:
                # 初期版の対照群では0が未計測の番兵値だった。生ログは保持し、表では欠測にする。
                for key in ('root_step_KL','root_step_max_KL','root_anchor_KL','root_anchor_max_KL'):m[key]=None
            m['config']=json.dumps(m['config']);m['Actual_RD_loss']=-m['reward'];metrics.append(m)
            for r in d['rollouts']:
                audit_native(p.parent.name,r)
                for a in r['actions']:
                    actions.append(dict(run=p.parent.name,update=m['update'],source=r['source'],voxel=r['voxel'],
                        phase=a['phase'],family=a['action']['family'],probability=a['probability'],
                        family_probability=json.dumps(a['family_prob']),reward=a['reward_after'],gain=a['immediate_gain'],
                        prefix_reward=a['reward_before'],score_function_advantage=r['final_reward']-a['reward_before'],
                        log_probability=a['log_probability'],candidate_count=a['candidates'],proposal_seed=a['proposal_seed'],
                        invalid=a['invalid'],outside_GT_support=a['outside_support'],
                        bits=a['bits'],main_bits=a['main_bits'],side_bits=a['side_metadata_bits'],
                        Actual_compression_percent=a['Actual_compression_percent'],D1=a['d1_psnr'],D2=a['d2_psnr'],
                        delta_bits=a['delta_bits'],delta_D1=a['delta_D1'],delta_D2=a['delta_D2'],
                        unchanged_native_input=a['unchanged_native_input'],Add=a['operations'].get('Add',0),Prune=a['operations'].get('Prune',0)))
    summaries=[]
    for p in sorted((root/'evaluations').glob('*/summary.json')):
        for r in json.loads(p.read_text()):summaries.append(dict(group=p.parent.name,**r))
        for q in p.parent.glob('*/completed.json'):
            d=json.loads(q.read_text());e=d['entry'];cloud=Path(e['source']).stem
            for run in d['rollouts']:audit_native(p.parent.name,run)
            curvesets.append((p.parent.name,cloud,d))
            for method,metrics_ in d['BD'].items():
                for metric,methods in metrics_.items():
                    for interpolation,b in methods.items():
                        bd.append(dict(group=p.parent.name,cloud=cloud,method=method,metric=metric,interpolation=interpolation,
                            BD_percent=b.get('bd_rate_percent'),strict_valid=b['status']=='ok' and b.get('strict_status','ok')=='ok',
                            quality_low=b.get('psnr_low'),quality_high=b.get('psnr_high')))
                        if b.get('bd_rate_percent') is not None:
                            from scipy.interpolate import Akima1DInterpolator,PchipInterpolator
                            from scipy.integrate import quad
                            def spline(rows):
                                x=np.array([v[metric+'_psnr'] for v in rows]);order=np.argsort(x)
                                f={'akima':Akima1DInterpolator,'pchip':PchipInterpolator}[interpolation](x[order],np.log10([v['bits'] for v in rows])[order])
                                return x[order],f
                            x,a=spline(d['baseline']);y,bf=spline(d['methods'][method]);lo=max(x[0],y[0]);hi=min(x[-1],y[-1])
                            nodes=sorted(set(float(v) for v in np.r_[x,y] if lo<v<hi))
                            value=100*np.expm1(quad(lambda v:float(bf(v)-a(v)),lo,hi,points=nodes,epsabs=1e-10,limit=100)[0]*np.log(10)/(hi-lo))
                            error=abs(value-b['bd_rate_percent'])
                            if error>1e-6:raise RuntimeError('独立積分が不一致')
                            integrals.append(dict(group=p.parent.name,cloud=cloud,method=method,metric=metric,interpolation=interpolation,error_percent=error))
            for method,rows in [('GT',d['baseline'])]+list(d['methods'].items()):
                for r in rows:
                    if r['bits']!=8*sum(Path(f).stat().st_size for f in r['actual']['streams']):raise RuntimeError('物理bits不一致')
                    if not np.isclose(r['bpp'],r['bits']/e['points'],rtol=1e-12):raise RuntimeError('bpp分母不一致')
                    points.append(dict(group=p.parent.name,cloud=cloud,method=method,voxel=r['voxel_size'],bits=r['bits'],bpp=r['bpp'],D1=r['d1_psnr'],D2=r['d2_psnr']))
    # 保存重みを固定した訓練観測上で比較する。Codecや品質ラベルは追加取得しない。
    from .experiment import probes
    from .learning import restore
    from .policy import distribution
    import torch
    torch.set_num_threads(2)
    bank=probes(protocol);initial_model,initial_cfg=restore(protocol['initial'])
    def root_observations(model,config):
        result=[]
        with torch.no_grad():
            for inputs,rows in bank:
                scores,labels,groups,family,mix,joint,_,_=distribution(model,inputs,rows,config)
                k=int(family.probs.argmax());g=groups[k];j=int(mix(scores[g]).probs.argmax());index=int(g[j])
                result.append((joint.clone(),index,rows[index],dict(zip(labels,map(float,family.probs)))))
        return result
    initial_obs=root_observations(initial_model,initial_cfg);root_changes=[];parameter_updates=[]
    initial_parameters=dict(initial_model.named_parameters())
    checkpoints=[(p.parent.name,p) for p in (root/'training').glob('*/step_*.pth')]
    for run,cp in sorted(checkpoints):
        model,config=restore(cp);current=root_observations(model,config)
        for name,p in model.named_parameters():
            delta=p.detach()-initial_parameters[name].detach()
            if not torch.isfinite(p).all():raise RuntimeError('保存重みが非有限')
            if not p.requires_grad and torch.count_nonzero(delta):raise RuntimeError('固定パラメータが変化')
            parameter_updates.append(dict(run=run,checkpoint=cp.name,parameter=name,trainable=p.requires_grad,
                elements=p.numel(),update_from_initial_l2=float(delta.norm()),max_absolute_update=float(delta.abs().max())))
        for i,((p,old_index,old_action,_),(q,index,action,fp)) in enumerate(zip(initial_obs,current)):
            rec=protocol['train'][i//9];v=rec['entry']['voxels'][i%9]
            root_changes.append(dict(run=run,checkpoint=cp.name,source=rec['entry']['source'],voxel=v,
                initial_to_current_KL=float((p*(p.log()-q.log())).sum()),
                greedy_changed=index!=old_index,initial_family=old_action['family'],current_family=action['family'],
                initial_ratio0=old_action['ratio0'],initial_ratio1=old_action['ratio1'],
                current_ratio0=action['ratio0'],current_ratio1=action['ratio1'],**{'P_'+k:v for k,v in fp.items()}))
    train_summary=[]
    if metrics:
        for name,g in pd.DataFrame(metrics).groupby('run'):
            a=pd.DataFrame([x for x in actions if x['run']==name]);follow=a[a.phase>0]
            train_summary.append(dict(run=name,updates=len(g),accepted_updates=int(g.accepted.sum()),
                mean_Actual_RD_loss=float((-g.reward).mean()),mean_Actual_compression_percent=float(g.Actual_compression_percent.mean()),
                mean_Root_reward=float(g.root_reward.mean()),mean_follow_gain=float(g.follow_gain.mean()),
                clip_rate=float(g.clipped.mean()),mean_parameter_update_l2=float(g.parameter_update_l2.mean()),
                mean_Root_gradient_l2=float(g.Root_l2.mean()),mean_Follow_gradient_l2=float(g.Follow_l2.mean()),
                mean_PG_gradient_l2=float(g.PG_l2.mean()),mean_regularizer_gradient_l2=float(g.Regularizer_l2.mean()),
                new_Actual_encodes=int(g.new_Actual_encodes.sum()),logical_transitions=int(g.logical_transitions.sum()),
                training_wall_seconds=float(g.seconds.sum()),follow_actions=len(follow),
                follow_positive_RD=int((follow.gain>0).sum()),follow_negative_bits=int((follow.delta_bits<0).sum())))
    gt_validity=[]
    from experiments.route8.rd import curves
    for role in ('train','validation'):
        for rec in protocol[role]:
            e=rec['entry'];path=Path(rec['folder'])/'frames'/e['id']/'baseline_curve.json'
            values=curves(json.loads(path.read_text()),json.loads(path.read_text()))
            for metric,methods in values.items():
                for interpolation,value in methods.items():
                    gt_validity.append(dict(role=role,source=e['source'],metric=metric,interpolation=interpolation,
                        strict_valid=value['status']=='ok' and value.get('strict_status','ok')=='ok',points=9))
    family_summary=[]
    if actions:
        af=pd.DataFrame(actions);af['stage']=np.where(af.phase==0,'Root','Follow')
        for (name,stage,family),a in af.groupby(['run','stage','family']):
            family_summary.append(dict(run=name,stage=stage,family=family,executed=len(a),
                positive_RD=int((a.gain>0).sum()),negative_bits=int((a.delta_bits<0).sum()),
                positive_RD_and_negative_bits=int(((a.gain>0)&(a.delta_bits<0)).sum()),
                mean_immediate_RD_gain=float(a.gain.mean()),mean_final_advantage=float(a.score_function_advantage.mean()),
                mean_delta_bits=float(a.delta_bits.mean()),invalid=int(a.invalid.sum()),
                unchanged_native=int(a.unchanged_native_input.sum())))
    tables=dict(Training=metrics,Training_summary=train_summary,Actions=actions,Family_summary=family_summary,Root_codec_audit=native_audit,Root_policy_changes=root_changes,Parameter_updates=parameter_updates,GT_curve_validity=gt_validity,Validation=summaries,BD_per_frame=bd,RD_points=points,Integral_check=integrals)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    with pd.ExcelWriter(out/'results.xlsx',engine='openpyxl') as writer:
        for name,rows in tables.items():pd.DataFrame(rows).to_excel(writer,sheet_name=name,index=False)
    if metrics:
        f=pd.DataFrame(metrics);fig,axes=plt.subplots(2,3,figsize=(14,8))
        for ax,column in zip(axes.flat,['Actual_RD_loss','Actual_compression_percent','root_reward','follow_gain','PG_l2','Regularizer_l2']):
            for name,g in f.groupby('run'):
                line=ax.plot(g['update'],g[column],alpha=.3,label=name+' raw')[0]
                ax.plot(g['update'],g[column].rolling(3,min_periods=1).mean(),color=line.get_color(),label=name+' SMA3')
            ax.set_title(column);ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=6);fig.tight_layout();fig.savefig(out/'training_raw_and_SMA3.png',dpi=160);plt.close(fig)
        # 確率と実行回数を分け、候補数や偶然のsample頻度を方策改善と混同しない。
        af=pd.DataFrame(actions)
        fig,axes=plt.subplots(2,len(f.run.unique()),figsize=(5*len(f.run.unique()),7),squeeze=False)
        for column,(name,g) in enumerate(af.groupby('run')):
            for phase,color in [(0,'tab:blue'),(1,'tab:orange'),(2,'tab:green')]:
                values=g[g.phase==phase].family.value_counts()
                axes[0,column].bar([str(x)+':'+str(phase) for x in values.index],values.values,color=color,alpha=.7)
            families=sorted(set().union(*(json.loads(x).keys() for x in g.family_probability)))
            for family in families:
                x=g.copy();x['p']=x.family_probability.map(lambda a:json.loads(a).get(family,0.))
                # 利用可能なFamilyが状態ごとに異なるため、Root/後続の平均を別々に描く。
                for label,z in [('Root',x[x.phase==0]),('Follow',x[x.phase>0])]:
                    if len(z):
                        z=z.groupby('update').p.mean();axes[1,column].plot(z.index,z.values,label=family+':'+label)
            axes[0,column].set_title(name+' executed family:phase');axes[0,column].tick_params(axis='x',rotation=75,labelsize=6)
            axes[1,column].set_title(name+' mean family probability');axes[1,column].set_ylim(0,1);axes[1,column].legend(fontsize=5)
        fig.tight_layout();fig.savefig(out/'family_probabilities_and_counts.png',dpi=160);plt.close(fig)
    sf=pd.DataFrame(summaries)
    if len(sf):
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for ax,metric in zip(axes,['d1','d2']):
            initial=sf[(sf.group=='v1_initial')&(sf.metric==metric)&(sf.interpolator=='akima')]
            for name in sorted(set(m['run'] for m in metrics)):
                color=None
                for method,style in [('Network','-'),('Root_only','--')]:
                    g=sf[(sf.metric==metric)&(sf.method==method)&(sf.interpolator=='akima')&sf.group.str.startswith(name+'_')].copy()
                    g['step']=g.group.str.rsplit('_',n=1).str[-1].astype(int);g=g.sort_values('step')
                    x=list(g.step);y=[r.formal_BD if r.valid==r.total else np.nan for r in g.itertuples()]
                    b=initial[initial.method==method].iloc[0]
                    # 候補被覆を変えた構成の学習前Actualは未測定。架空の始点へ接続しない。
                    if name!='guard_cover' or method=='Root_only':
                        x=[0]+x;y=[b.formal_BD if b.valid==b.total else np.nan]+y
                    line=ax.plot(x,y,'.'+style,label=name+':'+method,color=color)[0]
                    color=line.get_color()
            b=initial[initial.method=='Network'].iloc[0]
            if b.valid==b.total:ax.axhline(b.formal_BD,color='black',alpha=.5,linewidth=1,label='v1 reference')
            ax.set_xlabel('optimizer updates');ax.set_ylabel(metric+' strict all-four BD [%]');ax.legend(fontsize=5);ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'validation_strict.png',dpi=160);plt.close(fig)
    if points:
        pf=pd.DataFrame(points)
        for cloud,f in pf.groupby('cloud'):
            fig,axes=plt.subplots(1,2,figsize=(12,4))
            for (group,method),g in f.groupby(['group','method']):
                if method=='GT' and group!='v1_initial':continue
                for ax,key in zip(axes,['D1','D2']):
                    q=g.sort_values(key);ax.plot(q[key],q.bpp,'.-',label=group+':'+method)
            for ax in axes:ax.set_ylabel('bits / Original GT points');ax.grid(alpha=.2)
            axes[0].legend(fontsize=5);fig.tight_layout();fig.savefig(out/(cloud+'_RD.pdf'));plt.close(fig)
    protected=json.loads((root/'protected.json').read_text());changed=[p for p,h in protected.items() if sha256(p)!=h]
    if changed:raise RuntimeError('既存保護対象が変化: '+str(changed[:5]))
    valid_candidates=[r for r in decision['outcomes'] if r['beats_v1']]
    best=min(valid_candidates,key=lambda r:max(v['formal_BD'] for v in r['summary'] if v['method']=='Network' and v['interpolator']=='akima')) if valid_candidates else None
    if best:
        verified=root/('best_verified_'+best['group']+'.pth')
        if not verified.exists():shutil.copy2(best['checkpoint'],verified)
        if not (root/'best_verified_policy.pth').exists():shutil.copy2(best['checkpoint'],root/'best_verified_policy.pth')
        (out/'best_verified_selection.json').write_text(json.dumps(dict(checkpoint=best['checkpoint'],
            immutable_copy=str(verified),group=best['group'],selection_file=str(selection_file)),indent=2))
    lines=['# v1互換・Root更新安定化 実測報告','',
        '旧v1/v2・Native・旧checkpointは変更なし。比較は新規Train4/Validation4、8i既知4系列の別フレーム。独立Testは実施していない。',
        'AE0/SR2、Original GT基準MPEG D1/D2、全9点、総物理bits/Original GT点数bpp。Akima主/PCHIP補助。',
        '法線はOriginal GTのKNN16+MST推定で、公式CTC法線との一致は主張しない。',
        'Root格子49組・MLP・初期重み・階層greedyはv1と同一。新しいNetworkやTeacher教師ラベルは追加しない。',
        '学習可能パラメータ数: '+str(sum(p.numel() for p in initial_model.parameters() if p.requires_grad))+'. 凍結42.pthとNative重みはoptimizerに含めない。',
        'Rootの各更新KLと初期方策からのKLを訓練GT全9条件で制限する。正解行動の固定ではなく、Adam提案を実測方策KLでbacktrackingする。',
        'guard_localは累積anchorの飽和を切り分ける追加対照で、一更新KLだけを維持する。採否は同じ新規Validationで判定し、初期比較結果は上書きしない。',
        '共有パラメータなのでRoot/後続への更新を一意に分解しない。各勾配とcosine、共有実更新、Root機能KLを別々に記録する。',
        'Root_policy_changesは全保存stepを固定した再計算。初期対照群のオンラインRoot KL=0は未計測の番兵値であり、CSVでは欠測、再計算した実KLを別表へ保存する。',
        'RootのPGは最終報酬、後続のPGは最終報酬−行動前prefix報酬を使う。2段階の全離散行動を列挙した単体テストで期待報酬の微分と照合した。',
        '補足対照ではRoot/後続それぞれの正則化勾配も測定する。全体のPGが大きくても、ほぼゼロ報酬の後続行動では正則化が相対的に重要になるためである。旧実行の未記録値は推測で補完しない。',
        'entropy/KL切替と空間候補被覆は独立設定。同じGTの2量子化条件で元のprefix方策勾配を平均し、報酬の定義は変更しない。',
        '九点BDの追加勾配項は導入しない。まず単一条件目的のままRootを保護する比較であり、曲線全体との不一致は全9点Validationで検出する。',
        '候補生成乱数は方策と独立でseedを保存。完全一致のAdd/Prune座標集合だけを統合し、Native入力が同じでも未来の合法候補が異なる中間状態を同一視しない。',
        '', '```mermaid',
        'flowchart LR',
        'GT[Original GT] --> Q[既存の量子化・凍結42.pth Prune]',
        'Q --> S[既存のNative観測と構造特徴]',
        'S --> P[単一SelfPolicy]',
        'P --> E[合法X0 Add/Pruneへ展開]',
        'E --> C[Native符号化・SR復号]',
        'C --> S',
        'C --> R[訓練・Validationのみ Original GT D1/D2]',
        'R --> U[prefix方策勾配・任意のRoot更新KL制限]',
        'U --> P', '```',
        '', r'主報酬: $R=-\max_{m\in\{D1,D2\}}\log(B/B_{GT}(q_m))$。',
        r'主損失: $\widehat L=-K^{-1}\sum_i\sum_t(R_i-r_{i,t}^{prefix})\log\pi_\theta(a_{i,t}|s_{i,t})+\beta\mathcal R$。',
        'K=2条件/更新。Rootのprefix=0、後続のprefixは行動前に測定済みの報酬。支持範囲外は既存v1の端点rate＋正規化距離ペナルティを使用し、外挿しない。',
        'Codecと離散編集を通常微分しない。品質は訓練ラベルでありActorの特徴入力や推論時の候補再選択には使わない。',
        '', '|群|方式|指標|Akima正式平均[%]|有効/全フレーム|','|---|---|---|---:|---:|']
    for r in summaries:
        if r['interpolator']=='akima':lines.append('|%s|%s|%s|%s|%d/%d|'%(r['group'],r['method'],r['metric'],r['formal_BD'],r['valid'],r['total']))
    lines+=['','## 限定訓練の生値集計','',
        '|群|更新数|平均Actual圧縮[%]|平均RD損失|平均後続報酬差|clip率|新規encode|訓練秒|',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in train_summary:
        lines.append('|{run}|{updates}|{mean_Actual_compression_percent:.6f}|{mean_Actual_RD_loss:.6f}|{mean_follow_gain:.6f}|{clip_rate:.3f}|{new_Actual_encodes}|{training_wall_seconds:.1f}|'.format(**r))
    lines+=['','subset平均は有効数を明記し、全4フレーム正式値とは呼ばない。raw非単調積分は診断のみ。',
        '条件A（同じValidationでv1より両指標改善）: '+str(bool(best)),
        'Validation上の選定checkpoint: '+str(best['checkpoint'] if best else None),
        '条件B（両指標−5%以下）: '+str(any(r['condition_B'] for r in decision['outcomes'])),
        '長期移行適格: '+str(decision['eligible_for_long_training']),
        '正式な独立Testでの条件A/B達成: 未検証。Validation成功を最終Test成功と混同しない。',
        '長期ゲートは両指標のv1超え、後続による両BDの0.02ポイント以上改善、符号量とRDを同時改善するX2編集の存在を要求する。0.02は事前の実用移行ゲートで、評価値やPSNRを補正する許容幅ではない。',
        '移動平均は表示用SMA3のみ。生データを同時保存し、初期悪化や偽の収束を作らない。',
        '訓練報酬の時系列はフレーム・量子化条件・sample行動が異なる。SMAの低下だけを学習効果とせず、同じ固定Validationの更新前後を比較する。',
        '更新iの訓練報酬は、その更新前の方策でsampleした結果。checkpoint/Validationは更新後の重みであり、同じ時点の再評価値と混同しない。',
        '候補被覆を変更したguard_coverの同構成0更新Actualは未測定。v1初期値を架空の始点として結ばず、候補変更＋学習の効果と、同じ候補のままの継続学習を区別する。',
        '新規Actualだけでなくlogical transitions、共有cache再利用と更新数も併記する。共有cacheにより物理encode数は一致しないため、厳密な同一計算量の因果比較とは主張しない。',
        'v1の継続からの差は単体テストとinitial_reproduction.jsonで検証。最良の更新済み重みは改善が確認された場合だけbest_verified_policy.pthへ保存する。',
        '再現: python -B -m experiments.route8.selfplay_stable.run --run-root '+str(root)+' --stage status',
        '詳細: comparison_done.json、results.xlsx、各step checkpoint、Actions.csv。']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')
    (out/'audit.json').write_text(json.dumps(dict(protected_changed=changed,independent_integrals=len(integrals),
        max_integral_error=max((x['error_percent'] for x in integrals),default=0),Test_used=False,
        condition_A_validation=bool(best),condition_B_validation=any(r['condition_B'] for r in decision['outcomes']),
        eligible_for_long_training=decision['eligible_for_long_training']),indent=2))
    print('\n'.join(lines),flush=True)
