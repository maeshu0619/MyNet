"""完了済みRoute6の全9点・学習・保護検証を独立集計する。再圧縮しない。"""
import argparse
import hashlib
import json
import struct
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator,Akima1DInterpolator
from scipy.optimize import brentq
from scipy.integrate import quad
import torch
from utils.bdrate.curves import bd_rate,prepare_curve


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def vertex_count(path):
    with Path(path).open('rb')as file:
        for _ in range(200):
            line=file.readline().decode('ascii').strip()
            if line.startswith('element vertex '):return int(line.split()[-1])
            if line=='end_header':break
    raise ValueError('PLY点数headerがない: '+str(path))


def same_quality(base,row,metric):
    x,y,_=prepare_curve([r['bits']for r in base],[r[metric+'_psnr']for r in base])
    q=row[metric+'_psnr']
    if q<x[0]or q>x[-1]:return dict(status='outside measured GT support; no extrapolation',value=None)
    reference=float(10**PchipInterpolator(x,y,extrapolate=False)(q))
    return dict(status='ok',value=100*(row['bits']/reference-1),reference_bits=reference)


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False)
    if not (a.run/'acceptance.json').exists():raise RuntimeError('独立Test未完了。最終結果を生成しない')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    raw=[];summaries=[];low=[];means={};legacy_labels={};integration_checks=[]
    for label in ['validation_initial','validation_final','validation_reference_all','test_final']:
        report=read(a.run/(label+'.json'));legacy_labels[label]=report
        means[label]={}
        for metric in ['d1','d2']:
            for method in ['akima','pchip']:
                cases=[r['BD'][metric][method]for r in report['results']]
                means[label][metric+'_'+method]=float(np.mean([r['bd_rate_percent']for r in cases]))if all(r['status']=='ok'for r in cases)else None
        for case in report['results']:
            base=case['baseline'];mine=case['mine'];cloud=Path(case['source']).stem
            assert len(base)==len(mine)==9
            for b,r in zip(base,mine):
                row=dict(stage=label,cloud=cloud,voxel_size=r['voxel_size'],GT_bits=b['bits'],MINE_bits=r['bits'],
                         GT_bpp=b['bpp'],MINE_bpp=r['bpp'],Actual_C=r['Actual_C'],**r['counts'],
                         inference_seconds=r['inference_seconds'],codec_seconds=r['actual']['seconds'],
                         wrapper_bits=r['actual']['wrapper_bits'],SLNE_bits=r['actual']['slne_side_bits'])
                row['Original_GT_points']=int(round(b['bits']/b['bpp']))
                row['quantized_GT_points']=vertex_count(a.run/'frames'/cloud/('v_'+str(r['voxel_size']))/'grid.ply')
                side=Path(r['actual']['streams'][1]).read_bytes();fmt='<8sBId3dIQ';size=struct.calcsize(fmt)
                row['MINE_points']=int(np.frombuffer(side[size:],dtype='<u8',count=1)[0])
                row['MINE_decoded_points']=vertex_count(r['actual']['decoded_path'])
                assert row['MINE_points']==row['quantized_GT_points']+r['counts']['Add']-r['counts']['Prune']
                row['edit_percent_of_quantized_GT']=100*sum(r['counts'].values())/row['quantized_GT_points']
                for metric in ['d1','d2']:
                    for side,x in [('GT',b),('MINE',r)]:row[side+'_'+metric+'_PSNR']=x[metric+'_psnr'];row[side+'_'+metric+'_MSE']=x[metric+'_mse']
                    row[metric+'_PSNR_delta']=r[metric+'_psnr']-b[metric+'_psnr']
                    matched=same_quality(base,r,metric)
                    row[metric+'_matched_rate_percent']=matched['value'];row[metric+'_matched_status']=matched['status']
                    q,logb,_=prepare_curve([x['bits']for x in base],[x[metric+'_psnr']for x in base])
                    row[metric+'_GT_local_log10_rate_slope']=float(PchipInterpolator(q,logb).derivative()(b[metric+'_psnr']))
                    # 現在bitsで同品質-5%に必要な品質。実測GT区間外は数値を生成しない。
                    target=np.log10(r['bits']/.95)
                    if logb[0]<=target<=logb[-1]:
                        f=PchipInterpolator(q,logb,extrapolate=False)
                        needed=brentq(lambda z:float(f(z))-target,q[0],q[-1])
                        row[metric+'_extra_dB_for_pointwise_minus5']=needed-r[metric+'_psnr']
                    else:row[metric+'_extra_dB_for_pointwise_minus5']=None
                for bits in [8,16,32]:row['saving_'+str(bits)+'bits_C_percent']=-100*bits/b['bits']
                raw.append(row)
            fig,axes=plt.subplots(1,2,figsize=(11,4),layout='constrained')
            for metric,ax in zip(['d1','d2'],axes):
                for side,points in [('GT',base),('Route6',mine)]:
                    ax.plot([r[metric+'_psnr']for r in points],[r['bpp']for r in points],'o-',label=side)
                ax.set_xlabel(metric.upper()+' PSNR (dB)');ax.set_ylabel('physical bits / Original GT point count');ax.legend();ax.grid(alpha=.2)
                for method,result in case['BD'][metric].items():
                    summaries.append(dict(stage=label,cloud=cloud,metric=metric,interpolation=method,
                        **{k:v for k,v in result.items()if not isinstance(v,(dict,list))},
                        warnings=json.dumps(result.get('warnings',[])),crossings=json.dumps(result.get('crossings_psnr',[]))))
                    if result['status']=='ok':
                        x,y,_=prepare_curve([p['bits']for p in base],[p[metric+'_psnr']for p in base])
                        u,v,_=prepare_curve([p['bits']for p in mine],[p[metric+'_psnr']for p in mine])
                        interpolator=Akima1DInterpolator if method=='akima'else PchipInterpolator
                        f,g=interpolator(x,y),interpolator(u,v);left,right=result['psnr_low'],result['psnr_high']
                        knots=np.unique(np.r_[x,u]);knots=knots[(knots>left)&(knots<right)]
                        integral,error=quad(lambda q:float(g(q)-f(q)),left,right,points=knots,epsabs=1e-11,epsrel=1e-11)
                        checked=float(100*np.expm1(integral/(right-left)*np.log(10)))
                        difference=abs(checked-result['bd_rate_percent'])
                        assert difference<1e-8
                        integration_checks.append(dict(stage=label,cloud=cloud,metric=metric,method=method,
                            quadrature_BD=checked,stored_BD=result['bd_rate_percent'],absolute_error=difference,quad_error=error))
                # Test前に登録したGT(v4)～GT(v3)区間。全9点の補間関数を使用。
                endpoint={r['voxel_size']:r[metric+'_psnr']for r in base};interval=(endpoint[4.],endpoint[3.])
                for method in ['akima','pchip']:
                    result=bd_rate([r['bpp']for r in base],[r[metric+'_psnr']for r in base],
                        [r['bpp']for r in mine],[r[metric+'_psnr']for r in mine],method=method,interval=interval)
                    low.append(dict(stage=label,cloud=cloud,metric=metric,method=method,status=result['status'],
                        BD_percent=result['bd_rate_percent'],low=interval[0],high=interval[1],error=result.get('error')))
            fig.suptitle(label+' / '+cloud);fig.savefig(a.output/(label+'_'+cloud+'.png'),dpi=150);plt.close(fig)

    steps=[json.loads(x)for x in (a.run/'steps.jsonl').read_text().splitlines()]
    train=[];clip=[]
    for r in steps:
        train.append(dict(step=r['step'],cloud=Path(r['source']).stem,voxel=r['voxel'],seconds=r['seconds'],
            **r['cost'],**r['measurement']['counts'],D1_MSE=r['measurement']['d1_mse'],D2_MSE=r['measurement']['d2_mse'],
            CD=r['geometry']['CD'],edit_D1_MSE=r['geometry']['d1_mse'],edit_D2_MSE=r['geometry']['d2_mse'],
            gradient_L2=r['learning']['gradient_raw']['l2'],gradient_RMS=r['learning']['gradient_raw']['rms'],
            clipped_L2=r['learning']['gradient_clipped']['l2'],update_L2=r['learning']['update']['l2'],
            update_relative=r['learning']['update_relative'],clipped=r['learning']['clipped']))
        for name,v in r['learning']['component_gradients'].items():
            train[-1][name+'_gradient_L2']=v['l2'];train[-1][name+'_gradient_RMS']=v['rms']
        for role,v in r['learning']['clip_roles'].get('autonomous_gradient_groups',{}).items():
            clip.append(dict(step=r['step'],role=role,**v))
    training_run=Path(read(a.run/'training_provenance.json')['training_run'])if (a.run/'training_provenance.json').exists()else a.run
    initial=torch.load(training_run/'initial.pth',map_location='cpu');last=torch.load(training_run/('step_%06d.pth'%steps[-1]['step']),map_location='cpu')
    prefixes=dict(where=['drop_head.','add_head.'],actor_proposal=['den6_candidate_actor.','den6_candidate_proposal.'],
        amount_fine=['add_amount_head.','drop_amount_head.'],amount_coarse=['algorithmic_amount_selector_head.'],
        gate=['operation_gate_head.'],condition_where=['route6_where_condition'],
        condition_amount=['route6_amount_condition','route6_fine_condition'],condition_features=['route6_feature_condition'])
    for entry in clip:
        count=sum(initial['model'][n].numel()for n in last['optimizer_parameter_names']
            if n.startswith(tuple('actuator.'+p for p in prefixes.get(entry['role'],[])))and not n.endswith('exploration_log_scales'))
        entry.update(parameter_elements=count,raw_RMS=entry['before']/np.sqrt(count)if count else None,
                     after_RMS=entry['after']/np.sqrt(count)if count else None)
    delta=[]
    for name,before in initial['model'].items():
        after=last['model'][name];d=(after.double()-before.double()).norm().item()
        norm=before.double().norm().item()
        delta.append(dict(parameter=name,numel=before.numel(),update_L2=d,relative=d/norm if norm>0 else None,
                          optimizer_registered=name in last['optimizer_parameter_names']))

    ablations=read(ROOT/'experiments/route6/adjust_actual/completed.json')['rows']
    corrected=read(ROOT/'experiments/route6/redistribution_exact/completed.json')['rows']
    for row in ablations:
        if row['method'].startswith('D_'):
            fixed=next(r for r in corrected if r['voxel']==row['voxel'])
            row.update({k:fixed[k]for k in ['counts','bits','Actual_C','d1_psnr','d2_psnr']})
            row['actual_operations']=sum(fixed['counts'].values());row['corrected_integer_budget']=True
            row['codec_seconds']=read(ROOT/'experiments/route6/redistribution_exact'/str(row['voxel'])/'actual/result.json')['seconds']
        # 同じ訓練GTの全9点を参照。端点外はN/A。
        base=[read(p)for p in sorted((training_run/'frames/longdress_vox10_1056').glob('v_*/baseline.json'))]
        for metric in ['d1','d2']:
            row[metric+'_matched_rate_percent']=same_quality(base,row,metric)['value']
            b=next(r for r in base if r['voxel_size']==row['voxel'])
            row[metric+'_delta']=row[metric+'_psnr']-b[metric+'_psnr']
        row.update(row.pop('counts'))

    checks=read(ROOT/'experiments/route6/start_state.json');protection={}
    for name,before in checks['source_sha256'].items():
        data=(ROOT/name).read_bytes()
        if name=='train.py':
            # 実際の追加ブロックだけ除き、元ファイルとbyte単位で確認。
            lines=data.decode().splitlines(keepends=True)
            at=next(i for i,l in enumerate(lines)if 'from models.route6.entry import requested as _route6_requested' in l)
            del lines[at:at+6];data=''.join(lines).encode()
        protection[name]=hashlib.sha256(data).hexdigest()==before
    acceptance=read(a.run/'acceptance.json');selection=read(a.run/'selection.json')
    statistics=dict(steps=len(steps),negative_Actual_steps=sum(r['cost']['Actual_C']<0 for r in steps),
        mean_Actual_C=float(np.mean([r['cost']['Actual_C']for r in steps])),
        mean_step_seconds=float(np.mean([r['seconds']for r in steps])),
        median_step_seconds=float(np.median([r['seconds']for r in steps])),
        role_clip_step_fraction=float(np.mean([r['learning']['clipped']for r in steps])),
        mean_update_relative=float(np.mean([r['learning']['update_relative']for r in steps])))
    gap={m:100*(.95/(1+acceptance['BD'][m]/100)-1)if acceptance['BD'][m]is not None else None for m in ['d1','d2']}
    output=dict(means=means,training=statistics,acceptance=acceptance,selection=selection,source_protection=protection,
                additional_uniform_rate_change_required_for_BD_minus5=gap,
                gap_interpretation='diagnostic only; uniform rate multiplier at unchanged measured qualities, not achieved performance')
    (a.output/'summary.json').write_text(json.dumps(output,indent=2))
    (a.output/'integration_checks.json').write_text(json.dumps(integration_checks,indent=2))
    with pd.ExcelWriter(a.output/'results.xlsx',engine='openpyxl')as writer:
        for name,rows in [('Nine point RD',raw),('BD results',summaries),('Registered low band',low),('Training',train),
                          ('Gradient clip',clip),('Parameter updates',delta),('Adjust ablation',ablations),
                          ('Protection',[dict(file=k,unchanged=v)for k,v in protection.items()])]:
            frame=pd.DataFrame(rows)
            for col in frame:
                if frame[col].map(lambda x:isinstance(x,(dict,list))).any():frame[col]=frame[col].map(lambda x:json.dumps(x)if isinstance(x,(dict,list))else x)
            frame.to_excel(writer,sheet_name=name,index=False)
    for name,rows in [('RD_points',raw),('training',train),('gradients',clip),('BD',summaries),('low_band',low),('ablation',ablations)]:
        pd.DataFrame(rows).to_csv(a.output/(name+'.csv'),index=False)
    model_checks=read(ROOT/'experiments/route6/head_regression/checks.json')
    geometry_checks=read(ROOT/'experiments/route6/geometry_multi/checks.json')['cases']
    updates=read(ROOT/'experiments/route6/checkpoint_update_checks.json')
    train_frame=pd.DataFrame(train);clip_frame=pd.DataFrame(clip);point_frame=pd.DataFrame(raw)
    bd_frame=pd.DataFrame(summaries);low_frame=pd.DataFrame(low)
    role_table=clip_frame.groupby('role').agg(raw_L2_mean=('before','mean'),after_L2_mean=('after','mean'),
        raw_RMS_mean=('raw_RMS','mean'),after_RMS_mean=('after_RMS','mean'))
    role_table['clipped_steps']=clip_frame.assign(clipped=clip_frame['before']>clip_frame['bound']).groupby('role')['clipped'].sum()
    test_points=point_frame[point_frame.stage=='test_final']
    condition_table=test_points.groupby('voxel_size')[['Actual_C','d1_PSNR_delta','d2_PSNR_delta','edit_percent_of_quantized_GT']].mean()
    decision='達成'if acceptance['D1_D2_BD_minus5']else'未達（正常動作・勾配更新と性能合格は別）'
    text=f'''Route6 実装・実測報告 2026-12-03
===================================
最終判定: {decision}
独立Test全9点 Akima: {acceptance['BD']}
追加学習を実施したcheckpoint: {selection['checkpoint']}
評価成果物: {a.run.resolve()}
本報告とnumeric Excel/CSV/PNG: {a.output.resolve()}

1. 使用した方式と保護
42.pth（20261104/174041、元hash 4bf0b0108ef1a50ae941f16cb3c5f28fdee1f8df648d9b5bcd9112df70aa0667）を使用。
den6独立heuristic、legacy_route=True、学習済み42.pthは同じ方式ではない。
本方式は42.pthのautonomous/fast_unordered系を独立複製して微調整した。
元のNetwork/controller/args/loss/Route1～5/Codecは変更していない。
共有既存ファイルの変更は train.py:21 の明示Route6 dispatch6行のみ。
開始時hashとの一致（trainはその6行を除去して照合）: {protection}
元checkpoint・既存ログへの上書きなし。旧ルートを新方式へ置き換えていない。

2. 構成・条件入力
Original GT -> Route4規約の round(X/v)/重複除去 -> 整数X0
 -> 固定Route1特徴/GT Native SOPA観測 + log(v)条件残差
 -> 既存Amount/Where/Actor/Proposal/Gate -> 合法Add/Prune -> 整数MINE
 -> Native実符号化 -> main + side -> Native実復号 -> 物理座標v*Q_hat
 -> Original GT基準MPEG D1/D2
Backward: 実測scalar目的J -> (J-過去EMA)*log p(action|GT,v) -> 既存操作Head/条件係数 -> Adam
Native/離散集合/最近傍/pc_errorを通常微分してはいない。
log(v)の係数は128個（feature56/Amount48/Fine3/Where21）をゼロ初期化。
総パラメータ{model_checks['total']:,}、微調整登録{model_checks['trainable']:,}。
既存Critic/Student/Encoderなどは固定。新Critic/Attention/Scaling Networkは追加していない。
旧headのexploration_log_scales5要素は互換性のため残すが固定探索設定では経路未使用。
実際に変化したTensorは{len(updates['changed'])}個、固定パラメータ/buffer変化は{updates['frozen_or_buffer_changes']}。
v=1ではlog(v)=0なので条件残差自身の勾配はゼロであり、旧操作Headが更新を担う。
既存Critic等の互換処理は残っているため、旧コード全体を軽量化したという主張はしない。

3. 複製と依存関係
models/route6/network.py:Network.forward（元Networkの独立複製、条件feature追加）
models/route6/controller.py:VoxelEditController（独立複製、条件Where/AmountとAdjust mask）
models/route6/sampling.py:sample_joint_amounts/where_prefix_log_prob/clip_joint_gradients（独立複製）
models/route6/model.py:configuration/load_model/configure_finetuning/forward
models/route6/learning.py:objective/rd_slopes/Learner.update/save/resume
models/route6/geometry.py:GeometryReference.d1/full（固定GT KD-tree、全点D2）
models/route6/codec.py:Codec/worker（resident Native Codec、既存adapterを再利用）
models/route6/runtime.py:Experiment.run/validate/plan/export（専用訓練/9点評価）
既存utils/bdrate/grid_route.py, learned_worker.py:sparsepcgc, metrics.py:evaluate, curves.py:bd_rateを再利用。
既存モデル・データ・外部依存はbase_recipe.json/recipe_provenance.json/environment_*.jsonに記録。
ロード時はキー・形状・値を検査し、元42.pthにない4条件Tensor以外の欠落/余剰を許さない。

4. Adjust比較（訓練frame1056、同CPU/重み/Codec、診断2点。BD-rateではない）
{pd.DataFrame(ablations)[['voxel','method','bits','Actual_C','d1_psnr','d2_psnr','actual_operations','d1_matched_rate_percent','d2_matched_rate_percent']].to_string(index=False)}
A=元全操作、B=同じPlanからAdjust除外、C=同じPlanからAdd/Adjust除外、D=総操作予算をAdd/Pruneへ再配分。
Dのceilによる1操作差を修正し、v2は1211、v4は331操作で比較した。
Adjustは従来定義どおり1移動=1操作。occupancy反転数ではない。
mask後に再合成するRoute6と、Aから単に操作を除去したBは厳密には別Plan。
同品質rateは同じ訓練GTの9点PCHIP上で評価し、範囲外はNaN/N/A。外挿しない。
Adjust除外による品質回復と、予算再配分による符号量回復は同じ効果ではない。
Adjustは既定OFF。--allow-adjust/--redistribute-adjustは比較用。

5. 幾何評価
D1=max(mean_GT min_MINE ||x-y||², mean_MINE min_GT ||x-y||²)。CDは両平均の和。
D2はGT法線を再構成点へ転送し、MPEGの双方向点対平面MSEの最大を使う。
同距離点の法線/誤差を平均する。30近傍上限で曖昧ならNative全点評価へ戻す。
Original GTのKNN16 float32法線+既存MST符号整合を固定。CTC指定法線ではない。
D1差分では削除点を旧最近傍としたGTと、追加点で最近傍が変わる非編集GTも更新する。
変化が広い場合は全点法。D2の局所近似は採用せず全点法を使った。
保存済み実編集のMPEG照合（追加Codecなし）:
{json.dumps([dict(v=g['voxel'],matched=g['matched'],D1_full_seconds=g['D1_full']['seconds'],D1_delta_seconds=g['D1_incremental']['seconds'],D1_speedup=g['D1_speedup'])for g in geometry_checks],ensure_ascii=False,indent=2)}
小規模plane/irregularと実v1/v2/v4でMPEGテキスト精度内の一致を確認。
訓練18Stepでも差分D1と全点D1を照合した。訓練は現在、正確性診断のため両方を計算する。
CD対照は--geometry cdで残した。今回はCD方式の別18Step学習までは実施していない。
編集前MSEが小さくてもSR復号後MSEを保証しない。

6. 学習目的・正確な勾配経路
表示Actual圧縮損失: C=100*(B_MINE/B_GT-1) [%]（変更なし）。
J=ln(B/B0) + mean_m[10*s_m*ln(Ddecoded_m/Ddecoded0_m)] + 0.5*Eedit。
m=D1,D2。s_m=dlog10(B_GT)/dPSNRは訓練GTだけの9点PCHIP局所傾き。
Eedit=mean_m max(Dedit_m-DquantizedGT_m,0)/v²。CD対照はCD差/v²。
Jは局所RD接線で較正したペナルティであり、BD-rateや正確な同品質補間rateではない。
GT支持範囲外でもMSEペナルティ自体は定義されるが、GT同品質rateを外挿した値ではない。
方策目的は (J-b_previous_frame_condition)*log p。最初のbaseline0は無編集J=0。
過去教師を現在のon-policy actionとして再利用しない。新Surrogate/偽のpathwise微分も追加していない。
Amountはcategorical+Normalのlatent density、Whereは実際に訪問したPlackett-Luce prefix。
rejectした訪問候補はtrajectoryへ含め、未訪問suffixは周辺化する。
外生clean-Where coinで条件付けたlog probabilityを使い、その定数密度は勾配に影響しない。
Actual Rateと復号品質と編集幾何は、それぞれscalarとして同じlogpへ寄与する。
そのため成分勾配は符号に応じ同方向/逆方向であり、局所操作別の反実仮想creditを直接得る設計ではない。
今回18/18でRate項と復号品質項の符号が逆。負Actualは11/18だが負Jは4/18。
これは単純な勾配切断ではなく、多くの符号量削減が復号品質低下で相殺されていたことを示す。

7. 短期学習・勾配・保存再開
訓練: longdress1056/loot1005、各9条件、18更新、seed42、Adam lr1e-5。
{json.dumps(statistics,ensure_ascii=False,indent=2)}
役割別clip（Fineの巨大勾配で他groupの小勾配を縮小しない。任意のノルム均等化なし）:
{role_table.to_string()}
Fine Amountは18/18でclipされ、高分散は未解決。Whereの6Stepゼロはclean-Where分岐。
各StepのL2/RMS/成分勾配/clip前後/更新率はExcel Training/Gradient clip、raw update.jsonを参照。
checkpointはNN、新Adam、RNG、圧縮条件、微調整対象名を保存。optimizer対象不一致は明示エラー。
元NNと複製NNの実v4初期Forwardは座標/操作数bitwise一致（Adjust有効、CPUでの確認）。
照合JSONのlegacy=Trueは元クラスを選ぶPython引数名であり、CLIのlegacy_route=Trueではない。両者ともlegacy_route=False。
5つの旧Headは同一fixtureで出力・勾配・Adam更新が一致。
最終回帰試験665件中660合格、5 skip（CPU環境でCUDA対象など）。
GPUでの完全なForward/訓練数値一致や長期収束を確認したという主張はしない。

8. 固定Validation（同じ2frame/同じ9点/同CPU）
{json.dumps(means,ensure_ascii=False,indent=2)}
大きな差はAdjust除外の効果。微調整による改善はD1約0.0155pp、D2約0.0404ppに留まる。
source42/旧checkpointのrollback候補を残し、悪い方のD1/D2平均BDを最小にするcheckpointをValidationだけで選んだ。
小幅・片frameでは悪化もあり、長期追加学習の確実な根拠とせず18更新で停止した。

9. 独立Test・全9点
各系列の利用可能な最後から8番目を事前固定。元42の訓練100frameと非重複。
以前予定したredandblack1546/soldier0686は過去露出が見つかり、初回Test前に取り下げた。
旧run04は18更新+Validation完了後に自分のrunnerだけ意図的に停止。旧予定Testは実行していない。
使用履歴だけで全4系列の最後から8番目へ変更し、18,868件の小規模ログで該当なしを確認した。
これは調べた範囲内の監査であり、全ファイル/Codecの事前学習歴まで未使用と証明するものではない。
修正履歴とold protocolは削除/上書きせず保持。選定方式と重みはTest前に固定した。
Testフレーム別BD（全9点・共通PSNR区間、外挿/不利点除外/追加丸めなし）:
{bd_frame[bd_frame.stage=='test_final'][['cloud','metric','interpolation','bd_rate_percent','psnr_low','psnr_high','anchor_points','mine_points','warnings']].to_string(index=False)}
Voxel Size別平均（同一条件のCと品質差。BD-rateではない）:
{condition_table.to_string()}
元GT点数を両bppの分母に使用。D1/D2ともOriginal GT対最終復号点群。
全域Akima/PCHIPを別記し、平均は4frameの算術平均。
旧Route4全操作9点(+2.154/+3.039)、旧Prune-only9点(-0.983/-0.771)は別フレーム/一部GPUの参考値。
今回の独立Testと同一条件での先行論文超えを主張しない。

10. 低bitrate・目標不足量
固定GT品質区間[GT(v4),GT(v3)]へ全9点補間関数を積分。範囲外ならinvalid。
これはTest前に固定した補助評価であり、全域合格の代用ではない。
{low_frame[low_frame.stage=='test_final'].to_string(index=False)}
8/16/32bit減少のCは-100*k/B_GT。分母が小さいほど割合は大きいが、実際の削減bitが一定とは限らない。
各点の物理bits/同品質rate/8-16-32bit換算/追加必要dBはExcelとRD_points.csvを参照。
現在品質を固定したまま全rateを一律に掛ける理想診断で、BD=-5%へ必要な追加rate変化[%]: {gap}
これは未実施の診断値であり、達成済みの符号量削減ではない。

11. Codec・計算時間・メモリ
AE0/SR2、整数Codec入力v=1、物理scale=vは既存MYSP0001へ保存。一度量子化、一度実復号。
GTの18条件でNative X2集合とfloor(X0/4)、保存N0/N1が一致。Native X2座標は正規化座標。
GT Native整数CDF特徴と編集後確率は別。MINEは毎回Codecで全Contextを再計算した。
main + SLNE + wrapper の物理総bitsを計上。AE0 SLNE=0、wrapper584bit。
GT・MINEとも同じ定義。元論文のlogical count課金と同一ではない。
復号はdecoded X2とside保存N0/N1を用いる。GT/Plan/前処理NNはDecoderへ渡さない。
別processで保存streamだけからv4を再復号し座標集合の完全一致を確認。
今回は構造が変化する全PlanでActual実復号を使い、未検証のSR shortcutは採用していない。
実験は共有GPUが46.8/49.1GiB・100%使用のためCPU8threadで実施。GPU時間/速度の実測値はない。
CPU訓練Step平均{statistics['mean_step_seconds']:.3f}秒、中央値{statistics['median_step_seconds']:.3f}秒。3秒ではない。
親/NativeのLinux VmHWM・RSSはresource_samples.jsonlを参照。学習期親peak約10.53GiB、Native約3.1GiB。
resident Codecでモデルを各点再ロードしない。GT Native観測とGT KD-treeは固定入力だけcache。
同一AST/weights/device/thread/input byte hash/vの過去Actualだけread-only再利用し、cacheは新規測定と区別する。
学習で変化する特徴/grad付きTensor/過去Planをキャッシュ再生しない。新TestのActualを過去結果へ差し替えていない。
初期実装で重複していたentropy decodeを一回に削減し、v4のbits/座標一致を確認した。
CPU2threads二回decode5.876秒->CPU8threads一回3.352秒だが、全差を単一修正の効果とは主張しない。
初期失敗・中断・Adjust比較guard修正のログは残した。失敗を成功測定に数えない。

12. 結論と残る制約
条件入力・合法mask・復号MSE方策勾配・保存再開・9点評価の経路は実装/動作確認できた。
ただし最終性能合格は{decision}。源モデルの約-5%同一条件bits削減を、-5% BD-rateと読み替えていない。
主な制約は、候補PlanのRate/復号品質tradeoff、単一完成Planからの位置creditの弱さ、高分散、短期/少数訓練。
Codecは非微分で、編集MSEが小さくてもSR top-k/保存点数/周辺Contextで復号品質が変わる。
18更新でNetwork/条件係数が更新したことを、最適なPlan発見や長期収束の証拠とはしない。
未知Testでの事後設定変更は行わない。次の方式を設計するなら新しい独立Testを確保する必要がある。
今後は訓練データで品質を保つ有効Planの被覆と位置creditの改善を検証すべきで、loss倍率や強制Pruneで目標値へ寄せない。

13. 再現
cd /home/maejima/MasterEx/myNet
PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 /home/maejima/miniconda3/envs/myOA/bin/python -B train.py --test_route 6 --checkpoint /data/maejima/log/20261104/MyNetwork_train/pretrained/174041_SparsePCGC/42.pth --steps 18 --run-test --output /data/maejima/log/route6/NEW_UNIQUE_DIRECTORY
出力先は新規必須。CPU既定。GPUは--device cuda --codec-device cuda（今回未検証）。
微調整済み重みのValidation: python -B train.py --test_route 6 --mode evaluate --checkpoint {selection['checkpoint']} --output /NEW_DIRECTORY
保存再開: --resume {selection['checkpoint']}（別の新規output）。
今回の露出修正後評価再現: experiments/route6/evaluate_frozen.py --training-run {training_run.resolve()} --output /NEW_EVALUATION_DIRECTORY
再集計: python -B experiments/route6/summarize.py --run {a.run.resolve()} --output /NEW_REPORT_DIRECTORY
同じTestの再現は新しい未知Test実験とは呼ばない。
'''
    (a.output/'REPORT.txt').write_text(text)
    print(json.dumps(output,indent=2))


if __name__=='__main__':main()
