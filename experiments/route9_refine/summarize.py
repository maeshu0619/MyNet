"""生の学習記録と正式Validationを表・縦並び図へ集計する。数値補正はしない。"""
import argparse
import collections
import json
from pathlib import Path
import numpy as np
import pandas as pd
from utils.bdrate.io import sha256
from experiments.route9.run import atomic_json
from .run import SOURCE


def summarize(root):
    out=root/'report';out.mkdir(exist_ok=True)
    summary=[];training=[];actions=[];points=[];frames=[];costs=[]
    references=[('existing_initial',SOURCE/'validation/000000_full'),('existing_128',SOURCE/'validation/000128_full')]
    folders=references+[(str(p.parents[2].name)+'_'+p.parent.name,p.parent) for p in root.glob('*/validation/*/summary.json')]
    for label,folder in folders:
        s=json.loads((folder/'summary.json').read_text())
        for row in s['summary']:summary.append(dict(experiment=label,**row))
        for p in folder.glob('*/completed.json'):
            c=json.loads(p.read_text())
            for method,metrics in c['BD'].items():
                for m,values in metrics.items():
                    for interpolator,v in values.items():
                        frames.append(dict(experiment=label,frame=c['entry']['id'],method=method,metric=m,
                            interpolator=interpolator,BD=v.get('bd_rate_percent'),status=v.get('strict_status',v['status'])))
            for method,rows in dict(GT=c['baseline'],**c['methods']).items():
                for row in rows:
                    run=next((x for x in c['rollouts'] if x['voxel']==row['voxel_size']),None)
                    root_action=run['actions'][0]['action'] if run is not None else {}
                    points.append(dict(experiment=label,frame=c['entry']['id'],method=method,
                        voxel=row['voxel_size'],bits=row['bits'],bpp=row['bpp'],D1=row['d1_psnr'],D2=row['d2_psnr'],
                        N0=row.get('n0'),N1=row.get('n1'),N2=row.get('n2'),GT_original_points=c['entry']['points'],
                        Root_family=root_action.get('family'),Root_N0=run['root_result'].get('n0') if run else None,
                        Root_N1=run['root_result'].get('n1') if run else None,
                        follow_families=','.join(a['action']['family'] for a in run['actions'][1:]) if run else ''))
    for experiment in sorted(root.iterdir()):
        if not (experiment/'config.json').exists():continue
        used=0;new=0;seconds=0
        for path in sorted(experiment.glob('steps/*/measurement.json')):
            d=json.loads(path.read_text());used+=d['score_calls'];m=d['metric'];new+=m['new_Actual_encodes'];seconds+=m['seconds']
            runs=d['rollouts'];training.append(dict(experiment=experiment.name,update=d['update'],score_calls=used,
                Actual_compression_percent=np.mean([x['actions'][-1]['Actual_compression_percent'] for x in runs]),
                reward=np.mean([x['final_reward'] for x in runs]),Root_reward=np.mean([x['root_reward'] for x in runs]),
                Actual_RD_loss=-np.mean([x['final_reward'] for x in runs]),objective=m.get('objective'),
                follow_gain=np.mean([x['final_reward']-x['root_reward'] for x in runs]),Actor_loss=m['Actor_loss'],
                Root_PG=m.get('root_PG',m.get('part_gradient_l2',{}).get('Root',0)),
                Follow_PG=m.get('follow_PG',m.get('follow_PG_l2',0)),Root_clip=m.get('root_clip',m.get('clipped',False)),
                Follow_clip=m.get('follow_clip',m.get('clipped',False)),seconds=m['seconds'],
                Root_update=m.get('root_update'),Follow_update=m.get('follow_update'),
                Root_probability_before=m.get('sampled_Root_probability_before'),Root_probability_after=m.get('sampled_Root_probability_after')))
            for branch,run in enumerate(runs):
                for phase,a in enumerate(run['actions']):
                    # 共有Rootを軌跡数だけ重複計上しない。
                    if branch and phase==0:continue
                    actions.append(dict(experiment=experiment.name,update=d['update'],branch=branch,phase=phase,
                        family=a['action']['family'],gain=a['gain'],delta_bits=a['delta_bits'],delta_D1=a['delta_D1'],
                        delta_D2=a['delta_D2'],log_probability=a.get('log_probability'),
                        N0=a['action'].get('n0'),N1=a['action'].get('n1'),ratio0=a['action'].get('ratio0'),ratio1=a['action'].get('ratio1'),
                        Add=a['operations'].get('Add',0),Prune=a['operations'].get('Prune',0),layout=a['action'].get('layout'),
                        probability=a['family_probability'].get(a['action']['family'])))
        cost=dict(experiment=experiment.name,updates=max([x['update'] for x in training if x['experiment']==experiment.name],default=0),
                  score_calls=used,new_training_Actual=new,training_seconds=seconds)
        cost['validation_Actual']=sum(json.loads(p.read_text())['new_Actual_encodes'] for p in experiment.glob('validation/*/summary.json'))
        costs.append(cost)
    tables=dict(Comparison=summary,Frames=frames,RD_points=points,Training=training,Actions=actions,Cost=costs)
    for name,rows in tables.items():pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    with pd.ExcelWriter(out/'results.xlsx',engine='openpyxl') as writer:
        for name,rows in tables.items():pd.DataFrame(rows).to_excel(writer,sheet_name=name,index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=pd.DataFrame(training)
    if len(data):
        fig,axes=plt.subplots(6,1,figsize=(12,24))
        for ax,name in zip(axes,('Actual_compression_percent','reward','follow_gain','Root_PG','Follow_PG','seconds')):
            for label,g in data.groupby('experiment'):
                ax.plot(g.score_calls,g[name],alpha=.3)
                ax.plot(g.score_calls,g[name].rolling(4,min_periods=1).mean(),label=label)
            ax.set_title(name+' (raw and SMA4)');ax.set_xlabel('Scored decisions (shared Root once; Stop and cache included)');ax.grid(alpha=.2)
        axes[0].legend();fig.tight_layout();fig.savefig(out/'training.png',dpi=120);plt.close(fig)
    bd=pd.DataFrame(summary)
    if len(bd):
        fig,axes=plt.subplots(2,1,figsize=(12,10))
        labels=list(bd.experiment.unique())
        for ax,metric in zip(axes,('d1','d2')):
            for offset,method in [(-.18,'Root_only'),(.18,'Network')]:
                values=[]
                for label in labels:
                    rows=bd[(bd.experiment==label)&(bd.metric==metric)&(bd.method==method)&(bd.interpolator=='akima')]
                    values.append(float(rows.iloc[0].formal_BD) if len(rows) and rows.iloc[0].valid==rows.iloc[0].total else np.nan)
                ax.bar(np.arange(len(labels))+offset,values,width=.36,label=method)
            ax.set_xticks(np.arange(len(labels)));ax.set_xticklabels(labels,rotation=20)
            ax.set_title(metric.upper()+' strict-valid all-nine Validation');ax.set_ylabel('BD-rate %');ax.grid(axis='y',alpha=.2);ax.legend()
        fig.tight_layout();fig.savefig(out/'validation.png',dpi=120);plt.close(fig)
    rdf=pd.DataFrame(points)
    for frame,g in rdf.groupby('frame') if len(rdf) else []:
        fig,axes=plt.subplots(2,1,figsize=(12,9))
        for ax,metric in zip(axes,('D1','D2')):
            anchor=g[(g.experiment=='existing_initial')&(g.method=='GT')].sort_values(metric)
            ax.plot(anchor[metric],anchor.bpp,'k.-',label='GT')
            for label,m in g[g.method=='Network'].groupby('experiment'):
                m=m.sort_values(metric);ax.plot(m[metric],m.bpp,'.-',label=label)
            ax.set_xlabel(metric+' PSNR [dB]');ax.set_ylabel('bpp (Original GT denominator)');ax.grid(alpha=.2);ax.legend(fontsize=8)
        fig.tight_layout();fig.savefig(out/(frame+'_RD.png'),dpi=120);plt.close(fig)
    # 既存モデルとの両指標非劣化を満たした新モデルだけを正式候補として公開する。
    eligible=[]
    for p in sorted(root.glob('*/validation/*/summary.json'),key=lambda p:p.stat().st_mtime_ns):
        s=json.loads(p.read_text())
        if s.get('adoption_eligible'):eligible.append(s)
    if eligible:
        selected=out/'selected.json';previous=json.loads(selected.read_text()) if selected.exists() else {}
        best=previous if previous.get('adoption_eligible') else eligible[0]
        for candidate in eligible:
            if all(candidate['score'][m]<=best['score'][m] for m in ('d1','d2')):best=candidate
        best=dict(best,global_selection='sequential componentwise non-degradation; no Pareto tradeoff replaces adopted model')
        atomic_json(selected,best)
    else:
        atomic_json(out/'selected.json',dict(new_model_adopted=False,retained_checkpoint=str(SOURCE/'steps/000000/checkpoint.pth'),
            sha256=sha256(SOURCE/'steps/000000/checkpoint.pth'),reason='No evaluated new model meets both-metric non-degradation'))
    lines=['Route9 独立改良・Actual比較報告（2026-12-09）',
           '本報告の性能は既知の固定Validation4フレーム×全9点。独立Testではない。',
           'AE=0/SR=2、Voxel Size=1/1.25/1.5/1.75/2/2.25/2.5/3/4。',
           'Original GT基準MPEG D1/D2、元GT点数によるbpp、side込み物理bits。',
           'Akima主指標・PCHIP補助。外挿、PSNR丸め、RD点除外は行わない。',
           '', '1. 比較結果（全4フレームが有効な値だけを正式平均として表示）',
           '実験 / 方法 / D1 Akima / D2 Akima / D1 PCHIP / D2 PCHIP']
    for label in bd.experiment.unique() if len(bd) else []:
        for method in ('Root_only','Network'):
            vals=[]
            for interpolator in ('akima','pchip'):
                for metric in ('d1','d2'):
                    rows=bd[(bd.experiment==label)&(bd.method==method)&(bd.metric==metric)&(bd.interpolator==interpolator)]
                    if not len(rows):vals.append('not measured');continue
                    row=rows.iloc[0]
                    vals.append('%.9f%%'%row.formal_BD if row.valid==row.total else 'INVALID (%s/%s)'%(row.valid,row.total))
            lines.append(' / '.join([label,method]+vals))
    lines+=['','2. 計算量（score_callsは共有Rootを一度、Stopを含める判断数。新規Native回数とは別）']
    for row in costs:lines.append(json.dumps(row,ensure_ascii=False))
    lines+=['','3. 実装と勾配経路',
        '既存Route1～9のコード・重み・ログを変更せず、experiments/route9_refine/へ独立実装。',
        'GT/Voxel → 凍結Prune・Native観測 → Root Actor → 現在X0/X1/X2更新 → Follow Actor → 合法編集 → Native/MPEG。',
        'Root/Followは既存9,409パラメータActorの独立コピー。宣言上18,818学習パラメータ。',
        'Rootの判断条件層576はRoot Forwardで未使用。anchorは固定参照で学習対象外。',
        '既存共有Actorと同じ初期重み・Forwardを維持するlegacy候補モードを単体検証。',
        'Actor入力は既存68構造+11行動+12密度/SR+41局所構造+12判断条件。新しい大型Encoder/Criticはない。',
        'RootはRoot時点のActual目的を学習し、FollowはRootに条件付けた完成Planを学習する。',
        '元の共有Actorの最終Plan目的と同一の最適化問題とは呼ばない。Root保護を意図した階層目的である。',
        'c_m=ln(B/B_GT,m(PSNR_m)); worst=-max(c_D1,c_D2)。jointはworstと両指標平均の平均。',
        'relative_pareto Root報酬=-max_m(c_m(current)-c_m(initial Root))。参照Actualは訓練入力だけで生成。',
        'Rootに初期方策への継続的KL保護、Followとは別Adam/clipを適用。KLは全未知入力の保証ではない。',
        '同一Rootから独立に2本の後続をsample。iの各行動tの係数は',
        '0.5*[R_i-R_j-(R_prefix,i,t-R_root)]。相手とprefixは現在行動に依存しない。',
        'Rootのbaselineは過去のdataset別EMA。2軌跡Followは初回から相手の実測値をbaselineにできる。',
        '小離散空間の1段/2段で条件付き推定の勾配を厳密検算。Codecと離散座標を通常微分しない。',
        '初期重み・optimizer・RNG・条件・baseline・curriculumを保存再開し、Root/Follow干渉を単体検証。',
        '公開Teacher RDOの行動ラベルを今回の主損失には使用していない。初期Actor自体は既存の学習済みモデル。',
        '', '4. 仮説と判定',
        'legacy対照は旧runの16更新と全重みが一致。単なるrunner変更による改善ではない。',
        'Root凍結は既存Count能力の消失を防ぐが、Rootの新しい改善を学ぶ方式ではない。対照として扱う。',
        'joint報酬+anchor+2軌跡だけではD2非劣化を満たさず不採用。',
        'relative_paretoは初期Rootに対する各指標の変化を個別に見るため、片方の犠牲を訓練報酬に反映できる。',
        '2軌跡は分散低減を保証する魔法ではない。各trialの実測ノルム/clipとRDをTraining.csvで比較する。',
        '候補改良はFamilyの3空間代表log-mean集約、全編集親mask、共有親配置、X1配置違いAddを導入。',
        '候補版は初期の候補集合/入力が異なるため、学習効果と候補設計効果を完全分離したとは呼ばない。',
        '候補版はsoldierのD1がstrict-invalidとなり不採用。3/4平均やraw診断を全4フレームの正式値にしない。',
        '実例: longdress v3の64セルPruneは実902 X0削除、+32bit、D1 -2.2327dB、D2 -0.0040dB。',
        'soldier v2.5の64セルPruneは実1011 X0削除、bits差0、D1 -1.6637dB。candidate_failure.json参照。',
        'これらはNode数削減をActual gainとみなせない証拠。配置とGT被覆を認識しない広域Pruneが危険。',
        '追加特徴だけで有効編集を学べたとはいえず、この候補方式を正式推奨にはしない。',
        '', '5. 採用規則・結果の範囲',
        '同一Validation平均でD1/D2とも保護済み初期Network以下のcheckpointだけを採用候補とする。',
        '一度採用した試験モデルを、一方が悪化するPareto別解で置き換えない。selected.json参照。',
        'フレーム別悪化はFrames.csvへ全件保存。平均非劣化は全フレーム・未知Testの非劣化を保証しない。',
        '過去TeacherのD1 -3.657%/D2 -3.804%は別フレーム・条件の参考値。今回は同条件Teacher再測定をしていない。',
        'Teacher超え・独立Test -5%達成は未確認。既存Testで方式を再調整していない。',
        'Root→Fullの上積みを比較し、編集悪化を減らしただけの結果を新たなRD改善能力と混同しない。',
        '', '6. 残存課題と次の優先事項',
        '単一点報酬と9点曲線積分は異なる。今回の訓練は曲線全体を直接最適化していない。',
        'Family/Where/Amountの分離と、元GTの局所被覆・SR品質への特徴不足が後続編集の主な未解決点。',
        '次は元GT被覆情報とAmountに条件付けたWhereを優先し、同一Family/予算内の位置比較を小規模検証する。',
        'これは今回未検証の提案であり、効果や-5%達成を保証しない。',
        '同一形状の複数量子化による曲線目的、複数seed、Teacher同条件再測定、未知Testは未実施。',
        'success Curriculumは独立オプションと単体検証まで。今回の主比較はlegacy Curriculumで、Phase3の学習効果は未確認。',
        'モデル単独推論はTeacher探索/GT品質による再選択なし。選択後のNative観測更新は最大4判断で利用する。',
        'CPU/MPEGとNative前処理が主要計算時間。NN Forwardだけの時間をStep時間として報告しない。',
        'キャッシュを含むActual関数値再利用と、新規符号化回数をCost.csvで分離。短期結果から収束を断定しない。',
        '', '7. 成果物・再現',
        'results.xlsx / Comparison.csv / Frames.csv / RD_points.csv / Training.csv / Actions.csv / Cost.csv。',
        'training.pngは生値とSMA4、validation.pngと各frame_RD.pngは全点を表示。全パネル縦並び。',
        'モデル: selected.json / released_model.json。releaseは重み一致検証済みで旧checkpointを上書きしない。',
        '再読込検証: model_audit.json（cacheだけを使用し、新規Codecは禁止）。',
        '実行方法・式・独立オプション・保存再開は experiments/route9_refine/README.txt。',
        '標準の python train.py --test_route 9 は既存経路のままであり、新方式は独立runnerで明示起動する。']
    chosen=json.loads((out/'selected.json').read_text())
    if chosen.get('checkpoint'):
        cp=Path(chosen['checkpoint']);label=cp.parents[2].name+'_'+cp.parent.name
        lines+=['','8. 現在選択したcheckpoint',str(cp),'SHA256: '+sha256(cp),
                '平均の採用基準を満たしても、全フレームが改善した意味ではない。以下は初期Fullとの差（負が改善）。']
        fr=pd.DataFrame(frames)
        for frame in fr.frame.unique():
            differences=[]
            for m in ('d1','d2'):
                a=fr[(fr.experiment==label)&(fr.frame==frame)&(fr.method=='Network')&(fr.metric==m)&(fr.interpolator=='akima')]
                b=fr[(fr.experiment=='existing_initial')&(fr.frame==frame)&(fr.method=='Network')&(fr.metric==m)&(fr.interpolator=='akima')]
                if len(a) and len(b):differences.append(m.upper()+' %.9f pp'%(float(a.iloc[0].BD)-float(b.iloc[0].BD)))
            if differences:lines.append(frame+': '+', '.join(differences))
        lines+=['追加更新で両指標が悪化したcheckpointは、保存しても選択モデルへ置き換えない。',
                '今回の範囲では後続FullがRootを平均で上回らず、強い新規RD編集能力の獲得は未確認。',
                'Rootの単一訓練状態に対するanchorは、他状態のgreedy順位変化を防ぎきれない。',
                'Root改善の次の検証候補は、多様な訓練状態でのanchorと曲線全体の目的。これは今回未実装。']
    lines+=['','9. 検証状況',
            '関連44単体・回帰テスト合格（route9_refine_regression_complete_20261209.log）。',
            '旧run809ファイル、旧コードの保護対象、Native/既存checkpoint61項目の保護はpreservation.json参照。',
            '全保存RD点の物理streamサイズとbpp、releaseの再読込後の2点完全一致はmodel_audit.json参照。',
            'これらの正確性検証と、性能目標達成は別である。独立Testの最終合格条件は未達。']
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps(dict(cost=costs,eligible=len(eligible)),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);summarize(p.parse_args().root)
