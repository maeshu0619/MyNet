"""配置表現/SR診断の実測を集計。既存結果を改変せず新規ディレクトリに出力。"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import read_vertices,save_json
from experiments.route5_spatial.sr_diagnosis import cached_frame

DATA=Path('/data/maejima/log/20261202')


def read(path):return json.loads(Path(path).read_text())


def quality_delta(q,base,metric):return q['sparsepcgc_decoded_'+metric+'_psnr']-base['sparsepcgc_decoded_'+metric+'_psnr']


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.output;root.mkdir(parents=True,exist_ok=False);cases=[];grads=[];baseline_rows=[];comparisons=[]
    for number in(1,2):
        folder=DATA/('route5_spatial_compare%02d'%number);dataset=read(folder/'completed.json');comparisons.append(dataset)
        for row in dataset['baselines']:
            baseline_rows.append(dict(coverage=number==2,source=row['source'],voxel=row['voxel_size'],bits=row['bits'],
                D1=row['sparsepcgc_decoded_d1_psnr'],D2=row['sparsepcgc_decoded_d2_psnr']))
        for result in dataset['results']:
            r=result['record'];q=result['quality'];g=result['gradients']
            gt=next(b for b in dataset['baselines']if b['source']==result['source']and b['voxel_size']==1.)
            entry=dict(coverage=number==2,frame=Path(result['source']).stem,source=result['source'],method=result['method'],
                budget=result['budget'],Add=r['operations']['Add'],Prune=r['operations']['Prune'],GT_bits=r['GT_bits'],MINE_bits=r['MINE_bits'],
                Actual_Rate=r['rate_percent'],CD=r['CD'],cost=r['objective'],D1=q['sparsepcgc_decoded_d1_psnr'],D2=q['sparsepcgc_decoded_d2_psnr'],
                delta_D1=quality_delta(q,gt,'d1'),delta_D2=quality_delta(q,gt,'d2'),matched_D1=result['matched_D1'],matched_D2=result['matched_D2'],
                decisions=r['decisions'],clipped=g['clipped'],gradient_L2=g['raw_L2'],Actual_seconds=r['actual_seconds'],diagnostic_seconds=result['seconds'],
                X2_added=r['hierarchy_delta'][2]['added'],X2_removed=r['hierarchy_delta'][2]['removed'],input_hash=r['MINE_input_sha256'])
            cases.append(entry)
            for role,stats in g['roles'].items():
                grad=dict(coverage=number==2,frame=entry['frame'],method=result['method'],Add=entry['Add'],role=role,relative_update=stats['relative_update'])
                for stage in('before_clip','after_clip','update'):
                    for key in('l2','rms'):grad[stage+'_'+key]=stats[stage][key]
                for loss,by_role in g['loss_gradients'].items():
                    for key in('l2','rms'):grad[loss+'_'+key]=by_role[role][key]
                grads.append(grad)
    case_table=pd.DataFrame(cases)
    summaries=case_table.groupby(['coverage','method']).agg(cases=('Actual_Rate','size'),mean_Rate=('Actual_Rate','mean'),
        negative_Plans=('Actual_Rate',lambda x:int((x<0).sum())),mean_CD=('CD','mean'),mean_D1_delta=('delta_D1','mean'),mean_D2_delta=('delta_D2','mean'),
        mean_matched_D1=('matched_D1','mean'),mean_matched_D2=('matched_D2','mean'),clip_fraction=('clipped','mean'),
        mean_Actual_seconds=('Actual_seconds','mean'),mean_diagnostic_seconds=('diagnostic_seconds','mean')).reset_index()
    sr=read(DATA/'route5_spatial_sr03/completed.json');ordered=read(DATA/'route5_spatial_ordered01/completed.json')
    n1=read(DATA/'route5_spatial_n1control01/completed.json');sr_rows=[];controls=[]
    for item in sr['rows']:
        if 'control'in item:controls.append(item['control'])
    for origin,rows in [('N0_sweep',sr['rows']),('ordered_counts',ordered['rows']),('N0_fixed_N1',n1['rows'])]:
        for row in rows:
            if 'quality'not in row:continue
            step=row['step'];base=next(r for r in sr['rows']if r['step']==step and r['kind']=='saved_Rate_Plan')
            raw=base['quality'];gt=base['GT_quality'];q=row['quality'];bits=row.get('bits')
            entry=dict(step=step,experiment=origin,kind=row['kind'],bits=bits,Actual_confirmed=bits is not None,
                Rate_preserved_confirmed=bits==base['bits']if bits is not None else None,CD=row['CD'],
                D1=q['sparsepcgc_decoded_d1_psnr'],D2=q['sparsepcgc_decoded_d2_psnr'],
                D1_recovery=quality_delta(q,raw,'d1'),D2_recovery=quality_delta(q,raw,'d2'),
                D1_vs_GT=quality_delta(q,gt,'d1'),D2_vs_GT=quality_delta(q,gt,'d2'))
            if 'operations'in row:
                entry.update(correction_Add=row['operations']['Add'],correction_Prune=row['operations']['Prune'])
                source_record=read(DATA/('route5_bundle_train01/step_%06d/update.json'%step))['views'][0]
                if origin=='ordered_counts':points=read_vertices(DATA/('route5_spatial_ordered01/step_%d/%s.ply'%(step,row['kind'])))[0]
                elif origin=='N0_fixed_N1':points=read_vertices(DATA/('route5_spatial_n1control01/step_%d/corrected.ply'%step))[0]
                else:points=read_vertices(DATA/('route5_spatial_sr03/step_%d/%s.ply'%(step,row['kind'])))[0]
                original=set(map(tuple,cached_frame(source_record['source'])['universe']['xyz']));final=set(map(tuple,points))
                entry.update(final_net_Add=len(final-original),final_net_Prune=len(original-final))
            if bits is not None:
                entry['Actual_Rate']=100*(bits/read(DATA/('route5_bundle_train01/step_%06d/update.json'%step))['views'][0]['GT_bits']-1)
                entry['objective']=3*entry['Actual_Rate']+150*row['CD']
            sr_rows.append(entry)
    sr_table=pd.DataFrame(sr_rows)
    benchmark=read(DATA/'route5_spatial_benchmark01/benchmark.json');follow=read(DATA/'route5_spatial_followup01/completed.json')
    validation=read(DATA/'route5_spatial_followup01/evaluation/validation/summary.json')
    baseline=read(ROOT/'experiments/route5_spatial/baseline.json');protection=[]
    for name,expected in baseline['sha256'].items():
        actual=hashlib.sha256(Path(name).read_bytes()).hexdigest();changed=expected!=actual
        permitted=name==str(ROOT/'models/utils/training/route5_phase1.py')
        if changed and not permitted:raise RuntimeError('保護対象の予期しない変更: '+name)
        protection.append(dict(file=name,unchanged=not changed,permitted_dispatcher=permitted))
    refs=[]
    for file in('models/modules/route5_spatial_policy.py','models/utils/pointcloud/route5_spatial_bundles.py','models/utils/training/route5_spatial_training.py',
        'models/modules/hierarchical_sparse_encoder.py','models/utils/training/route5_bundle_runtime.py',
        '../compress/octree/SparsePCGC/test/coder.py','../compress/octree/SparsePCGC/models/decoder.py'):
        for node in ast.walk(ast.parse((ROOT/file).read_text())):
            if isinstance(node,(ast.FunctionDef,ast.ClassDef))and node.name in('SpatialBundlePolicy','candidate_logits','plan','describe','raw_structure','spatial_candidates','main','save_spatial','load_spatial','forward','factor_losses','upscale','downscale','upsample'):
                refs.append(dict(file=file,symbol=node.name,line=node.lineno))
    facts=dict(HEAD=baseline['head'],summaries=summaries.to_dict('records'),SR_corrections=sr_rows,SR_controls=controls,
        benchmark=benchmark,fixed_validation=validation['statistics'],followup=follow,protected_files=len(protection),
        new_tests=7,total_tests=653,main_training_steps=0,tests_heldout_unchanged=True,Test_used=False,BD_rate_measured=False,
        performance_qualified=False,reason='配置識別とNative SR一致は確認。Actual/同品質改善gateは両比較とも不成立。主学習/512/Test/BD-rateへ拡張しない。')
    save_json(root/'facts.json',facts)
    with pd.ExcelWriter(root/'results.xlsx',engine='openpyxl')as writer:
        for name,table in [('summary',summaries),('Actual_cases',case_table),('gradients',pd.DataFrame(grads)),('GT_RD_3points',pd.DataFrame(baseline_rows)),
            ('SR_corrections',sr_table),('SR_equivalence',pd.DataFrame(controls)),('CPU_benchmark',pd.DataFrame(benchmark['rows']).drop(columns=['warm_measurements'])),
            ('source_references',pd.DataFrame(refs)),('protection',pd.DataFrame(protection))]:table.to_excel(writer,sheet_name=name,index=False)
    for name,table in [('Actual_cases',case_table),('summary',summaries),('gradients',pd.DataFrame(grads)),('SR_corrections',sr_table)]:table.to_csv(root/(name+'.csv'),index=False)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for coverage,axis in zip((False,True),axes):
        subset=summaries[summaries.coverage==coverage];axis.bar(subset.method,subset.mean_Rate);axis.axhline(0,color='grey')
        axis.set_title('Native coverage '+str(coverage));axis.set_ylabel('Mean Actual Rate (%)');axis.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed-budget frozen-weight diagnosis; NOT a learning curve');fig.tight_layout();fig.savefig(root/'Actual_comparison.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5))
    for step,group in sr_table.groupby('step'):
        for metric,axis in zip(('D1','D2'),axes):axis.scatter(group.CD,group[metric+'_recovery'],label='training step '+str(step))
    for metric,axis in zip(('D1','D2'),axes):axis.set_xlabel('Edited CD');axis.set_ylabel(metric+' recovery from saved Plan (dB)');axis.axhline(0,color='grey');axis.legend();axis.grid(alpha=.2)
    fig.suptitle('SR count corrections: direct diagnostics and confirmed Actual are separated in Excel');fig.tight_layout();fig.savefig(root/'SR_quality.png',dpi=150);plt.close(fig)
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for fi,source in enumerate(sorted({b['source']for b in baseline_rows})):
        for mi,metric in enumerate(('D1','D2')):
            axis=axes[fi,mi];base=sorted([b for b in baseline_rows if b['source']==source and not b['coverage']],key=lambda b:b['bits'])
            axis.plot([b['bits']for b in base],[b[metric]for b in base],'o-',label='GT (3 Actual points)')
            for method in('legacy','spatial','mean-control'):
                selected=case_table[(case_table.source==source)&(case_table.method==method)&~case_table.coverage]
                axis.scatter(selected.MINE_bits,selected[metric],label=method)
            axis.set_title(Path(source).stem+' '+metric);axis.set_xlabel('Physical total bits');axis.set_ylabel(metric+' PSNR (dB)');axis.grid(alpha=.2);axis.legend(fontsize=7)
    fig.suptitle('Pointwise RD diagnosis; no MINE RD curve or BD-rate');fig.tight_layout();fig.savefig(root/'RD_diagnosis.png',dpi=150);plt.close(fig)
    fig,axis=plt.subplots(figsize=(13,3));axis.axis('off');axis.set_xlim(0,13);axis.set_ylim(0,3)
    labels=['GT hierarchy\nNative GT context','Shared Encoder\n7,296 params','Concrete rate/SR\nlayout candidates','Shared stem delta\nsite MLP + LME','Categorical Plan\n<=8 Bundles','Actual Rate\n+ edited CD']
    for i,label in enumerate(labels):
        x=.9+i*2.1;axis.text(x,1.8,label,ha='center',va='center',fontsize=8,bbox=dict(boxstyle='round',facecolor='#e5eff8'))
        if i<5:axis.annotate('',(x+1.35,1.8),(x+.8,1.8),arrowprops=dict(arrowstyle='->'))
    axis.text(6.5,.55,'Same Policy MLP: 10,816 parameters. No new trainable module. Score-function gradient only.',ha='center',fontsize=9)
    fig.tight_layout();fig.savefig(root/'architecture.png',dpi=150);fig.savefig(root/'architecture.svg');plt.close(fig)
    restore=next(r for r in sr_rows if r['kind']=='restore_counts_feasible'and r['step']==24)
    original=next(r for r in sr_rows if r['kind']=='saved_Rate_Plan'and r['step']==24)
    lines=['Route5 配置条件付きBundle / Native SR 最終報告','HEAD: '+baseline['head'],'',
        '1. 結論',
        '実装・配置識別・勾配・保存再開・Native SR一致は確認した。Actual圧縮性能の改善は確認できず、有効方式として採用しない。',
        '圧縮損失-10%、D1/D2 BD-rate-5%は未達。主学習0更新。固定Validationは転用初期重みで全Keep。未知Test/全域BD-rate/512更新へ進めない。','',
        '2. 同一重み/2訓練frame/128実編集/Actual回数の比較',summaries.to_string(index=False),
        '各被覆設定で各方式4 Actual。共有GT曲線用4 Actualを追加。合計24 MINE+共有GT4=28 Actual。新旧は同じcheckpoint64重み。',
        '旧=元Bundle。spatial=新配置表現。mean-control=新しい同一候補でstem差分を外し平均してからMLPする対照（元旧方式そのものではない）。',
        '初期表現の評価であり、新表現を長期学習したモデルの比較ではない。全ケース負Rateは0。固定seed/4caseの有限結果を一般的不可能性とは扱わない。',
        '各caseは条件付き位置の一更新probe後に初期重み/Adamをリセット。主学習の継続更新として数えない。',
        'Budget/配分は外部で固定した比較条件なので、その未sampleのlogpは0。自由予算の実学習を検証したという主張はしない。','',
        '3. 変更した入力・構成',
        'core: route5_spatial_bundles.py / route5_spatial_policy.py / route5_spatial_training.py。旧ファイルの変更はroute5_phase1.pyの明示dispatcherのみ。',
        'Encoder7296 + Policy10816 =18112 params、学習モジュール2、PyTorch子module18。旧Bundleと一致。',
        '入力X0整数座標からX0～X4のGT特徴を取得。候補ごとに全X0追加/削除座標、X1/X2/X3のbefore/after maskと26近傍、deltaNを保持する。',
        'X1 tokenごとにGT anchorの5階層特徴160次元を取り出す。共有Encoder.stemのbefore/after59入力による差分160次元を加算する。',
        'これは全編集後Encoder/SOPAを再計算した特徴ではない。Native8特徴と確率はGT参照のまま。編集後Actual確率と混同しない。',
        'Policy入力336=局所160+global160+descriptor16。MLP336->32 GELU->1は元の重みをそのまま使う。',
        'descriptorはX0変更の符号付き8 child bits、局所XYZ3、Rate/品質role、残予算、log予算、GT p、Add/Prune balance。',
        'score(B)=logsumexp_i MLP_theta([h_GT_i+delta_stem_i,g_GT,d_i])-log(number of tokens)。',
        '単純平均の前に消えていた配置を、局所構造差分と非線形処理後の集約で識別する。fixtureで同じanchor/編集数の別child位置が異なるscoreになることを確認。',
        'token数の特徴集約正規化と、trajectory勾配を選択回数で縮小する処理は別。後者は行っていない。','',
        '4. 候補と方策勾配',
        'Rate候補はcoarse X2 Add/Prune/同一X3交換、品質候補はX2不変のSR Add/Prune。品質残予算をRate候補へ混ぜず、別候補として選択する。',
        'X0の実追加/削除数を課金する。全実測で128編集、重複/競合棄却0、Adjust0。候補間選択と次候補生成で更新済み整数maskを使う。',
        '候補生成の乱数Rはtheta非依存。pi_theta(B|S,R)の選択logpだけを加算し、未実行候補のlogpは足さない。',
        'Voxel vの編集確率=sum_B pi_theta(B|S,R)*1[v in B]。具体的な位置は候補配置の選択を介してthetaに依存する。',
        '各候補内部をVoxelごとの独立categoricalで選び直す方式ではない。この粒度の制約は残る。',
        '損失Cost=3*100*(B_MINE/B_GT-1)+150*CD_edit、CD_editは既存の両方向二乗距離平均の和。',
        'Actualと離散座標は非微分。Costをdetachしたscore-function推定、旧Bundleのaction非依存EMA/正しい2 Plan式/clip1/Adam3e-4を再利用。',
        'Native確率帯被覆は既存の候補生成機構だけを再利用した追加対照。gain教師/報酬/固定採択ではない。両設定で性能は未改善。','',
        '5. SR直接評価の一致・速度',pd.DataFrame(controls).to_string(index=False),
        'AE0/SR2では復元=frozen_native_SR(X2,N1,N0)。同一X2・同一counts・同一Native並びならX0細部のWhereはSR入力に入らない。',
        'Canonical X2からの2例は復号集合一致だがNative入力順序と異なった。これだけで一般に同じ品質と保証しない。',
        '一度Actual復号したNative X2順序を保存し、同じ並び/同じSRモデル/同じtop-kで2例の完全一致を再確認した。補正3件もActualと集合一致。',
        'Native順序取得の初回entropy decodeは別途必要。その後の同一X2 count比較ではencode/decode 0回でSRだけを呼ぶ。',
        '新しいX2構造のNative並びを無償で得られるとは主張しない。通常訓練のActual品質を無条件に置換しない。周期Validationは既存の実復号/MPEGを維持。',
        'SR専用追加Actualは計3件。未Actualの候補bitsは空欄にし、Native SR直接診断とbitstream実復号を分離。','',
        '6. SR品質補正の実測',sr_table.to_string(index=False),
        'step24の保存済みPlan: 825 Add、38640bits、ActualRate-0.185988841%。GT品質68.9185/70.8375dB。',
        'GT countsへの補正でbits維持、D1 %.4f->%.4f、D2 %.4f->%.4f dB。まだGT品質まで回復していない。'%(original['D1'],restore['D1'],original['D2'],restore['D2']),
        '編集CD %.10f->%.10f、現在Cost %.10f->%.10f。品質を改善する補正を現在目的関数が不利に評価する具体例。'%(original['CD'],restore['CD'],original['objective'],restore['objective']),
        'bits一定で編集CDが増えるため、正のloss係数の単純調整だけではこの2 Planの目的関数順位は逆転しない。',
        'SR品質への学習信号は監視だけでは追加されない。情報表現の改善だけでこの目的の不一致を解決したとは報告しない。',
        '補正操作数はRate Planからの追加差分、final_netはOriginal GTからの最終集合差分。相殺を重複課金していない。',
        '825補正は約0.12%だが少数16/64補正より大きい対照であり、最初の微小補正と別扱い。counts合わせは訓練frameの診断OracleでNN成果ではない。','',
        '7. 計算量・学習・採否',pd.DataFrame(benchmark['rows']).drop(columns=['warm_measurements']).to_string(index=False),
        'Encoderは同一コード/同一重み。測定したEncoder秒数差はcache/共有資源の変動で、設計高速化の証拠ではない。',
        '候補+Policyは旧約0.072秒、新約0.305秒。位置情報を保持する追加計算はある。Actual/MPEG/逆伝播は上記CPU推論測定に含めない。',
        '比較secondsはActual復号/MPEG/成分別逆伝播診断も含む。本訓練のStep時間として報告しない。主学習0のためその速度は未測定。',
        '配置識別は改善、Actualの価値識別は未実証。GT p/局所mask差分は編集後のSOPA確率モデル全体を表していない。',
        '候補空間全体/再学習後の有効性はこの4条件・初期転用重みの結果だけでは否定できない。自明なKeepを性能改善として採用しない。',
        '最も確実に確認できた問題は編集CDとSR復号品質の教師不一致。次は新Criticを増やすより、周期復号品質を方策の幾何教師へどう反映するかを別実験で検証する必要がある。',
        '今回は指定された2項目的を維持し、未検証の品質loss/代理gain/強制Prune/損失補正を入れていない。新経路は明示実験設定だけで、通常Routeの代替へ採用しない。','',
        '8. 保護・テスト・再現',
        '既存646+新7=653テスト合格。新CLIの2更新+1再開と3連続更新はモデル/RNG完全一致。旧schema loaderは新schemaを拒否。',
        '保護SHA %dファイル。許可変更はroute5_phase1.pyのspatial-bundles dispatcherのみ。Route1-4/旧Route5/Native/旧checkpointとログは維持。'%len(protection),
        '新runnerの初回テストでNumPy整数のJSON保存不備を発見し、座標をPython整数listへ変換した。計算値/Native測定値は変更しない。',
        'SR診断ではprogress排他保存/decoded_pathメタ不備を修正し、既存の正しいNative結果を照合再利用。無意味なActual再実行はしない。',
        '初期N1対照のinfeasibleは一時的N0減少を許さない診断solverの制約だった。合法再配置を許すn1controlで修正再検証済み。不可解決の物理制約と扱わない。',
        'counts solverの小子数優先は所定countsへの予算適合だけの診断機構で、NN候補選択やActual gainのHeuristicには導入していない。',
        '全PSNRはOriginal GT対Native復元。MPEG pc_error v0.13.4、peak1023、dropdups2、共通GT Open3D KNN16推定法線。公式CTC法線ではない。',
        '同品質診断は3実測GT RD点へのPCHIP log10(bits)補間。外挿/PSNR丸め/不利な点の削除はしない。MINEの全曲線がなくBD-rateは未計測。',
        '再現CLIと出力先は../README.txt。グラフは診断であり学習曲線ではない。','',
        '9. ソース根拠',pd.DataFrame(refs).to_string(index=False)]
    (root/'REPORT.txt').write_text('\n'.join(lines)+'\n')
    manifest={str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest()for p in root.rglob('*')if p.is_file()}
    save_json(root/'manifest.json',manifest);print(root)


if __name__=='__main__':main()
