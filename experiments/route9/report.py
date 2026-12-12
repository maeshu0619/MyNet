"""生の記録と正式BDを分離し、達成していない値を成功と表示しない。"""
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
from utils.bdrate.io import sha256


def report(root,plots_only=False):
    out=root/'report';out.mkdir(exist_ok=True);os.environ.setdefault('MPLCONFIGDIR',str(root/'tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    metrics=[];actions=[];bd=[];rd=[];probabilities=[]
    for path in sorted((root/'steps').glob('*/measurement.json')):
        if not path.parent.name.isdigit():continue
        d=json.loads(path.read_text());m=dict(d['metric']);m['part_gradient_l2']=json.dumps(m['part_gradient_l2']);m['curriculum']=json.dumps(m['curriculum']);metrics.append(m)
        for a in d['rollout']['actions']:
            for family,probability in a['family_probability'].items():
                probabilities.append(dict(update=m['update'],decision=a['phase'],family=family,probability=probability,
                    executed=int(family==a['action']['family'])))
            actions.append(dict(update=m['update'],family=a['action']['family'],phase=a['phase'],gain=a['gain'],
                bits=a['bits'],delta_bits=a['delta_bits'],D1=a['d1_psnr'],D2=a['d2_psnr'],invalid=a['invalid'],
                scored_candidates=a['scored_candidates'],materialized_templates=a['materialized_templates'],
                family_prototypes=a.get('family_prototypes'),count_candidates_available=a.get('count_candidates_available'),
                where_depth=len(a['location_path']),log_probability=a['log_probability'],
                family_probability=json.dumps(a['family_probability']),proposal_seconds=a['proposal_seconds'],codec_seconds=a['codec_seconds'],
                Add=a['operations'].get('Add',0),Prune=a['operations'].get('Prune',0)))
    for path in (root/'validation').glob('*/summary.json'):
        value=json.loads(path.read_text())
        if value['summary'] is not None:
            for row in value['summary']:bd.append(dict(tag=value['tag'],update=int(value['tag'].split('_')[0]),**row))
        for case in path.parent.glob('*/completed.json'):
            c=json.loads(case.read_text())
            for method,rows in [('GT',c['baseline'])]+list(c['methods'].items()):
                for row in rows:
                    if row['bits']!=8*sum(Path(s).stat().st_size for s in row['actual']['streams']):raise RuntimeError('物理bits不一致')
                    if not np.isclose(row['bpp'],row['bits']/c['entry']['points'],rtol=1e-12):raise RuntimeError('bpp分母不一致')
                    rd.append(dict(tag=path.parent.name,source=c['entry']['source'],method=method,voxel=row['voxel_size'],
                        bits=row['bits'],bpp=row['bpp'],D1=row['d1_psnr'],D2=row['d2_psnr'],evaluation_class=c['evaluation_class']))
            fig,axes=plt.subplots(2,1,figsize=(12,8))
            for ax,metric in zip(axes,('d1','d2')):
                for name,rows in [('GT',c['baseline'])]+list(c['methods'].items()):
                    rows=sorted(rows,key=lambda r:r['voxel_size'])
                    ax.plot([r['bpp'] for r in rows],[r[metric+'_psnr'] for r in rows],'.-',label=name)
                ax.set_xlabel('Physical bits / Original GT points');ax.set_ylabel(metric.upper()+' PSNR');ax.grid(alpha=.2)
            axes[0].legend();fig.suptitle(c['entry']['id']+' / '+c['evaluation_class']);fig.tight_layout()
            fig.savefig(out/('RD_'+path.parent.name+'_'+c['entry']['id']+'.png'),dpi=120);plt.close(fig)
    timings=[]
    for path in sorted((root/'actions').glob('*.json')):
        d=json.loads(path.read_text());a=d['audit']
        timings.append(dict(action_step=d['action_step'],optimizer_step=d['optimizer_step'],seconds=d['seconds'],
            frame_preparation_seconds=d['frame_preparation_seconds'],new_Actual_encodes=d['new_Actual_encodes'],
            family=a['action']['family'],proposal_seconds=a['proposal_seconds'],codec_seconds=a['codec_seconds']))
    tables=[('Training',metrics),('Actions',actions),('Action_timing',timings),('Family_probability',probabilities),('Validation',bd),('RD_points',rd)]
    if not plots_only:
        for name,rows in tables:pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
        with pd.ExcelWriter(out/'results.xlsx',engine='openpyxl') as writer:
            for name,rows in tables:pd.DataFrame(rows).to_excel(writer,sheet_name=name,index=False)
    if metrics:
        f=pd.DataFrame(metrics);fig,axes=plt.subplots(6,1,figsize=(12,24))
        for ax,name in zip(axes.flat,['Actual_RD_loss','Actual_compression_percent','reward','follow_gain','PG_l2','seconds']):
            ax.plot(f['update'],f[name],alpha=.4,label='raw');ax.plot(f['update'],f[name].rolling(8,min_periods=1).mean(),label='SMA8')
            ax.set_title(name);ax.grid(alpha=.2)
        axes.flat[0].legend();fig.tight_layout();fig.savefig(out/'training.png',dpi=150);plt.close(fig)
    if timings:
        f=pd.DataFrame(timings);fig,axes=plt.subplots(2,1,figsize=(12,8))
        axes[0].plot(f.action_step,f.seconds,'.-');axes[0].set_title('One action (not an optimizer Step)')
        if metrics:
            m=pd.DataFrame(metrics);axes[1].plot(m['update'],m.seconds,'.-')
        axes[1].set_title('Completed trajectory + optimizer update')
        for ax in axes:ax.axhline(10,color='r',linestyle='--');ax.set_ylabel('Seconds');ax.grid(alpha=.2)
        fig.tight_layout();fig.savefig(out/'timing.png',dpi=150);plt.close(fig)
    if probabilities:
        f=pd.DataFrame(probabilities);f=f[f.decision>0]
        if len(f):
            fig,axes=plt.subplots(2,1,figsize=(12,8))
            for family,rows in f.groupby('family'):
                axes[0].plot(rows.groupby('update').probability.mean(),label=family)
                axes[1].plot(rows.groupby('update').executed.sum(),label=family)
            axes[0].set_title('Follow Family probability');axes[1].set_title('Executed follow actions')
            for ax in axes:ax.set_xlabel('Optimizer Step');ax.grid(alpha=.2)
            axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'family.png',dpi=150);plt.close(fig)
    if bd:
        f=pd.DataFrame(bd);fig,axes=plt.subplots(2,1,figsize=(12,8))
        for ax,metric in zip(axes,('d1','d2')):
            for method in ('Network','Root_only'):
                rows=f[(f.metric==metric)&(f.method==method)&(f.interpolator=='akima')].sort_values('update')
                rows=rows[(rows.valid==rows.total)&rows.formal_BD.notna()]
                ax.plot(rows['update'],rows.formal_BD,'.-',label=method)
            ax.set_title(metric.upper()+' strict-valid all-nine Validation');ax.set_ylabel('BD-rate %');ax.grid(alpha=.2)
        axes[0].legend();fig.tight_layout();fig.savefig(out/'validation.png',dpi=150);plt.close(fig)
    if plots_only:return
    # 旧経路の全保護対象。train.pyの変更は追加dispatchだけであることをsetupで検証済み。
    protected=json.loads((root/'protected.json').read_text());changed=[p for p,v in protected.items() if sha256(p)!=v]
    if changed:raise RuntimeError('保護対象が変化: '+str(changed[:5]))
    best=json.loads((root/'best_validation.json').read_text()) if (root/'best_validation.json').exists() else None
    achieved=best is not None and best['trained'] and all(v<=-5 for v in best['score'].values())
    status=json.loads((root/'training_status.json').read_text()) if (root/'training_status.json').exists() else {}
    result=dict(status=status,best=best,goal_Validation_only=achieved,independent_Test_used=False,
        goal_independent_Test_achieved=False,old_protected_changed=changed)
    (out/'summary.json').write_text(json.dumps(result,indent=2))
    lines=['# Route9：学習型階層提案とActual RD自己探索','',
        'Encoder側の学習可能PolicyがFamily→階層位置→編集範囲を生成する。候補位置は固定hash poolに限定せず、全合法leafに一様混合の正の確率を残す。',
        '単一Policyの同じ重みで全判断を行う。既存8,833＋零初期化12→48の576＝9,409学習可能パラメータ。Root初期Forwardはv1と一致する。',
        '新しいCritic・Teacher正解模倣・Surrogate報酬は追加しない。整数X0を合法Add/Pruneへ展開し、実物理bitsと実復号MPEG D1/D2で評価する。',
        '主報酬は負のworst log matched rate。Actorは最終報酬−prefix報酬−過去の状態baselineで選択列log probabilityを重み付ける。baseline更新はActor更新後。',
        '位置の全leaf一様混合はlogaddexpで周辺化する。未選択のleafやTemplateへActual教師を割り当てない。LPは内部選択列の確率で、同一Planに至る別経路の合算確率とは呼ばない。',
        'Phase1は広域探索、Phase2は改善経験の学習、Phase3は実測改善を条件に集中する。改善が消えれば探索を戻す。全Phase到達・単調な損失低下・教師超えを保証しない。',
        '探索はepsilon混合で維持し、正則化betaは既定0。Rootには一更新KLだけを任意に制限し、初期方策への恒久的な距離上限は設けない。',
        'Countは全体SR保存数を変えるMacro。構造編集のX0予算とは別にcount範囲を制約し、両者の実Add/Prune数をログへ保存する。Adjustなし。',
        '同一入力・設定のActual関数値は旧cacheから読み取り再利用するが、行動は毎回現在Policyでsampleする。旧cacheも既存v1/v2も変更しない。',
        '設定とStep単位はsettings.json/training_status.jsonを参照。fast/legacyは完成軌跡＋optimizer更新。streamingだけが一行動単位であり、optimizer時間を別記する。',
        '初回のGT九点、Prune観測、worker起動は前処理時間として別記する。Cold総待ち時間から隠さない。',
        'diagnosticモードは少数RD点の動作検証で、BD-rateや教師超えの証拠ではない。旧Test結果を方式の調整に使わない。',
        '結果: '+json.dumps(result,ensure_ascii=False),'',
        'raw/SMA8は表示のみ。実測値を補正しない。モデル選択はstrict-validな全九点・全固定Validationのworst D1/D2 Akima。PCHIPも保存する。',
        '実行設定・分割・除外された訓練GT曲線はprotocol.json/settings.json、全stepのoptimizer/RNGはsteps/に保存する。']
    (out/'REPORT.md').write_text('\n\n'.join(lines)+'\n');print(json.dumps(result),flush=True)
