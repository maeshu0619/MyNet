"""Read-only aggregation of finite route-3 experiments into JSON/XLSX/text.

No codec, Network, checkpoint writes or training are performed here.
An existing output directory is never replaced. Failed/incomplete runs are
reported as such, and are never counted as measured validation results.
"""
import argparse
import json
from pathlib import Path
import statistics


def mean(values):
    values=[v for v in values if v is not None]
    return statistics.mean(values) if values else None


def lines(path):
    return [json.loads(line) for line in path.open()] if path.is_file() else []


def summarize(root):
    data=dict(user_log=json.loads((root/'user_log_audit.json').read_text()),
        historical=json.loads((root/'additional_log_audit.json').read_text()),
        legacy=json.loads((root/'legacy_actual_comparison.json').read_text()),
        training=[],validation=[],gradients=[],source_gradients=[],operation_gradients=[],capacity=[],resources=[])
    for name in ('categorical_matched','categorical_rate_aux','local_matched','local_stopped','amount_conditioned_matched','default_smoke','default_matched_smoke','default_conditioned_smoke'):
        folder=root/name/'checkpoints/simple_route_v1'
        rows=lines(folder/'steps.jsonl')
        if not rows:continue
        data['training'].append(dict(run=name,steps=len(rows),complete=(folder/'completed.json').is_file(),
            negative_actual_steps=sum(r['actual_percent']<0 for r in rows),
            profitable_steps=sum(r['gradients']['profitable'] for r in rows),
            actual_percent_mean=mean([r['actual_percent'] for r in rows]),
            geometry_mean=mean([r['geometry'] for r in rows]),
            actor_clip_rate=mean([r['gradients']['actor_clipped'] for r in rows]),
            seconds={k:mean([r['seconds'][k] for r in rows[-12:]]) for k in rows[0]['seconds']},
            source=str(folder/'steps.jsonl'),
            limitation='six production-order steps only' if 'smoke' in name else '60-step runs repeat one training frame; not full-data convergence or final benchmark'))
        for role in rows[0]['gradients']['modules']:
            data['gradients'].append(dict(run=name,module=role,
                **{k:mean([r['gradients']['modules'][role][k] for r in rows]) for k in rows[0]['gradients']['modules'][role]}))
        for source,roles in rows[0]['gradients']['source_gradient_l2'].items():
            for role in roles:
                data['source_gradients'].append(dict(run=name,source=source,module=role,
                    mean_l2=mean([r['gradients']['source_gradient_l2'][source][role] for r in rows]),
                    note='matched_rd: compression + rd correction form the total rate score; source L2 norms cannot be added as scalars'))
        for source,operations in rows[0]['gradients'].get('source_operation_gradients',{}).items():
            for op,metrics in operations.items():
                data['operation_gradients'].append(dict(run=name,source=source,operation=op,
                    **{k:mean([r['gradients']['source_operation_gradients'][source][op][k] for r in rows]) for k in metrics}))
        for path in sorted(folder.glob('validation_*.json')):
            v=json.loads(path.read_text())
            for frame in v['frames']:
                for point in frame['points']:
                    data['validation'].append(dict(run=name,episode=v['episode'],frame=frame['frame'],
                        ae=point['condition']['scale_ae'],sr=point['condition']['scale_sr'],
                        actual=point['actual_percent'],d1_delta=point['mine_d1']-point['baseline_d1'],
                        d2_delta=point['mine_d2']-point['baseline_d2'],
                        bd_d1=frame['bd_rate']['d1'].get('bd_rate_percent'),
                        bd_d2=frame['bd_rate']['d2'].get('bd_rate_percent'),
                        add=point['action']['executed_counts']['Add'],
                        prune=point['action']['executed_counts']['Prune'],
                        adjust=point['action']['executed_counts']['Adjust'],source=str(path)))
        resource=lines(root/(name+'.resources.jsonl'))
        if resource:
            data['resources'].append(dict(run=name,max_process_tree_gpu_mib=max(sum(r['gpu_mib'].values()) for r in resource),
                max_process_tree_rss_mib=max(sum(r['rss_mib'].values()) for r in resource),
                note='GPU sum includes the resident codec process; not Network parameters alone'))
    for name in ('capacity_longdress','capacity_joint'):
        for row in lines(root/name/'actual.jsonl'):
            b,m=row['baseline'],row['mine']
            data['capacity'].append(dict(run=name,layout=row['layout'],profile=row['profile'],
                ae=row['condition']['scale_ae'],sr=row['condition']['scale_sr'],actual=row['actual'],
                geometry=row['geometry']['chamfer'],
                d1_delta=m['sparsepcgc_decoded_d1_psnr']-b['sparsepcgc_decoded_d1_psnr'],
                d2_delta=m['sparsepcgc_decoded_d2_psnr']-b['sparsepcgc_decoded_d2_psnr'],
                **{stream+'_delta_bits':m['sparsepcgc_'+stream+'_bits']-b['sparsepcgc_'+stream+'_bits'] for stream in ('sopa_main','slne','wrapper')},
                source=str(root/name/'actual.jsonl'),label='hand-chosen diagnostic; not learned inference'))
    if (root/'bd_diagnostic/run_status.json').is_file():
        data['invalidated_pilot_bd_status']=json.loads((root/'bd_diagnostic/run_status.json').read_text())
    if (root/'bd_final/run_status.json').is_file():
        data['separate_bd_status']=json.loads((root/'bd_final/run_status.json').read_text())
        data['separate_bd_summary']=json.loads((root/'bd_final/summary.json').read_text())
    if (root/'bd_conditioned_final/run_status.json').is_file():
        data['conditioned_bd_status']=json.loads((root/'bd_conditioned_final/run_status.json').read_text())
        data['conditioned_bd_summary']=json.loads((root/'bd_conditioned_final/summary.json').read_text())
    for name in ('extended_phase_summary','decoder_count_summary','decoded_support_audit',
                 'amount_conditioning_initial_comparison','test_results_delivery','legacy_preservation_delivery',
                 'test_results_complete','legacy_preservation_complete'):
        path=root/(name+'.json')
        if path.is_file():data[name]=json.loads(path.read_text())
    return data


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    opt=parser.parse_args();data=summarize(opt.root)
    opt.out.mkdir(parents=True,exist_ok=False)
    with (opt.out/'summary.json').open('x') as handle:json.dump(data,handle,indent=2,ensure_ascii=False)
    import openpyxl
    from openpyxl.styles import Font
    book=openpyxl.Workbook();book.remove(book.active)
    tables=dict(UserLog=data['user_log']['conditions'],Validation=data['validation'],
        Training=data['training'],Gradients=data['gradients'],SourceGradients=data['source_gradients'],
        OperationGradients=data['operation_gradients'],Capacity=data['capacity'],Resources=data['resources'])
    if 'extended_phase_summary' in data:tables['PhaseOracle']=data['extended_phase_summary']['selected']
    if 'decoder_count_summary' in data:tables['CountOracle']=data['decoder_count_summary']['rows']
    if 'separate_bd_summary' in data:tables['IndependentBD']=data['separate_bd_summary']['summary']
    if 'conditioned_bd_summary' in data:tables['ConditionedBD']=data['conditioned_bd_summary']['summary']
    for title,rows in tables.items():
        sheet=book.create_sheet(title)
        if not rows:continue
        columns=list(rows[0]);sheet.append(columns)
        for row in rows:
            sheet.append([json.dumps(row.get(k),ensure_ascii=False) if isinstance(row.get(k),(dict,list)) else row.get(k) for k in columns])
        for cell in sheet[1]:cell.font=Font(bold=True)
        sheet.freeze_panes='A2';sheet.auto_filter.ref=sheet.dimensions
        for column in sheet.columns:sheet.column_dimensions[column[0].column_letter].width=min(max(len(str(c.value or '')) for c in column)+2,60)
    book.save(opt.out/'comparison.xlsx')
    selected=[r for r in data['validation'] if r['run']=='categorical_matched' and r['episode']==10]
    text=['2026-11-28 route 3: 原因調査・最小構成の改修とActual検証',
        '', '結論：Amount探索の消失と候補の偏りは修正した。ただし全条件Actual約-5%とBD-rate約-5%は未達。',
        '勾配が非ゼロ、テスト合格、同条件符号量が減ったことだけをBD-rate改善とは扱わない。',
        '', '1. 元ログと比較条件',
        data['user_log']['source'],
        '全5079 Step、最後はEpisode51。条件あたり845～848 Stepであり、長期収束の完了を示すログではない。',
        '比較元20261104/174041のEpisode100ではcompression=-4.696304だがactual_compression=+5.509294%。',
        'Episode200のActualは-5.244217%。代理compression列とActual列、単一条件と6条件の経験数を混同しない。',
        '旧モデルの末期はAdd/Adjustがほぼ0。圧縮由来勾配もReplayも残っており、全面的な勾配切断ではない。',
        'Whereの一部の大きな平均係数に対してtanhが順位変更を弱める。これは離散方策の勾配切断とは異なる。',
        '', '2. 採用した標準ルート3',
        '32次元条件付き状態 -> 小規模Actor -> 3つのcategorical Amount + Where係数 -> 合法合成 -> 1 PlanのActual。',
        'Actor/独立state-valueを合わせて7458パラメータ（WhereのAmount条件付けなしは7287）。PointTransformer、Patch Network、Candidate Critic、Surrogateは生成しない。',
        'Amount[%] = 0, .005, .01, .02, .05, .1, .2, .3, .4, .6, 1, 2, 3。操作上限を変更すれば既定binsも上限へ整合する。',
        '3操作を同時にサンプル。探索混合確率は15%、有効なActual教師の初発見後128+1024回の条件別更新で0.5%へ滑らかに縮小。',
        '探索は半分独立、半分Add/Prune同率。両者とも全域を保持し、特定Amountや保存Planへ強制しない。',
        'Nativeの正・負・中立gain帯を保持し、coded singletonのPruneを残す。完成PlanのActual総当たりはしない。',
        'Whereはlinear係数、Native固定context gainを全条件共通の学習可能初期係数に使用する。den6のAmount表ではない。',
        'したがって初期Whereが完全に無先験という主張もしない。学習とNative初期化の寄与は追加ablationが必要。',
        '元GTの実復号誤差・候補移動先距離3特徴を追加。固定観測だけをキャッシュし、学習済み特徴を使い回さない。',
        '', '3. 損失・勾配',
        'C = 100*(B_MINE/B_GT-1)。SOPA+SLNE+wrapperの実ファイルbitsを合計。Original GTを参照して復号品質を測定する。',
        '比較用rate_aux J = 3*C + 150*max(G-tau,0) + .25*RD。Cの実測値自体は補正しない。',
        'Actualは非微分なので、(J-J_noedit-V(state))*log pi(action|state)のscore-functionでActorを更新。',
        '利益を実測した訓練行動のReplayは別の尤度回帰。現在のon-policy教師として再使用しない。',
        'categorical Replayは探索mixtureではなくbase policyのCEを用い、極小確率binへも有限の回帰勾配を保つ。',
        '圧縮・幾何・RD・baseline・Replayの勾配L2/RMS、clip、実パラメータ更新をsteps.jsonlへ保存する。',
        '既定matched_rd：J=3*mean(R_D1,R_D2)+150*max(G-tau,0)。測定済み訓練GT Pareto RD曲線をPCHIP補間する。',
        '共通範囲外はRDを捏造せず、明示した品質制約fallback。訓練GT bankのみimportし、評価点群のbankは使わない。',
        'rate_auxは実測C=-5.4266%、RD=+6.4970%の悪いRD行動を有利(J=-13.6272)と評価した。matched_rdはC=-5.4137%、RD=+6.4322%を不利(J=+20.3248)と正しく区別した。',
        'この目的の矛盾を解消するためmatched_rdを既定にした。60 StepのBDがrate_auxより良かったという主張ではない。',
        'auto GT bankは既存logから現在の訓練frame identity・Codec重み・metric・peakが適合するOriginal GT実測だけを私有runへ複製する。MINE教師や評価frameは取り込まない。',
        '', '4. 同じ初期重み・seed・Actual回数の比較',
        'categorical+decoded、1訓練frameを60回、6条件各10回。Validationは別frame longdress1151。',
        'これは過学習sanity checkであり、100frame/Episodeの全訓練・複数seed汎化検証ではない。',
        '初期mean D1/D2 BD +45.462266% -> rate_aux +3.799504%、matched_rd +4.350660%。どちらも未達。',
        'matched_rdのValidation Actual / D1差[dB] / D2差[dB]:']
    text += ['AE=%d SR=%d: %+.6f%% / %+.6f / %+.6f'%(r['ae'],r['sr'],r['actual'],r['d1_delta'],r['d2_delta']) for r in selected]
    text += ['', '5. 未採用の小型local Where比較',
        '4472パラメータ。候補の局所MLPからGumbel/Plackett-Luce順位をサンプルし、実際に必要なprefix尤度を用いる。',
        '棄却・予算超過だけの末尾順位を積分消去するテストを追加。ReplayはAmountのみで、Plan報酬を個別候補教師へ均等配分しない。',
        'local_matchedとlocal_stoppedのActual/BD/clipはcomparison.xlsx参照。初期化・学習経路が異なるため、係数Actorとの初期重み一致は主張しない。',
        '標準のWhereをこの未確立方式へ強制変更せず、--simple_where_mode localで比較実行可能。',
        '', '6. 圧縮改善が全条件で同じにならない実測理由',
        '同一共同profileでAE=1/SR=0: SOPA -6768bit、SLNE +3336bit、総C=-1.743336%。',
        'AE=0/SR=1: SOPA -6768bit、SLNE 0bit、総C=-5.426555%。SLNEと分母の違いを無視できない。',
        'balanced_nativeのjoint profileはraw Cが-5.43%でもD1 BD +11.91853%、D2 BD +10.63422%。',
        '候補が良い確率でも、編集後の周辺contextとSLNE、最終復号品質まで良いとは限らない。',
        '現在の固定gainはGT contextの差分観測。編集後context、局所SLNE cost、複数編集の総Deltaを正確に予測するものではない。',
        '有限profileで全条件-5%かつ品質維持の証拠は得られていない。不可能性の証明でもない。',
        '', '7. 従来ルート・互換性',
        '1/2の既存引数は8i/MVUB/UVGで一致。Network本体AST、train.py/test.py、既存圧縮loss/worker/codec呼出しソースは不変。',
        'Falseを編集前snapshot/編集後で実際に1 Stepずつ実行し、loss・bits・操作数のログ一致、計測勾配/更新ノルム一致。',
        '全更新tensorの最大差は%.12g。全重みbitwise一致とは報告しない。'%data['legacy']['maximum_updated_tensor_difference'],
        '旧Gaussian checkpointの推論は保存設定/legacy defaultsを復元。新しいcategorical方式への学習再開は新規runが必要。',
        '既存checkpoint/log/codecソース/利用者の実行中processは変更・停止していない。検証は専用出力先。',
        '', '8. 実行', 'python train.py --test_route 3',
        'matched RD比較: python train.py --test_route 3 --simple_objective matched_rd --simple_training_rd_bank <訓練GTのみの実測bank>',
        'local比較: python train.py --test_route 3 --simple_where_mode local --simple_objective matched_rd',
        '旧Gaussian比較: --simple_amount_mode gaussian --simple_quality_features none --simple_candidate_layout uniform --simple_where_prior neutral --simple_where_transform tanh --simple_initial_where_std .75 --simple_min_std .15 --simple_objective rate_aux --simple_training_rd_bank ""',
        '', '9. 限界と次の優先事項',
        'raw Cの改善をBD改善と呼ばない。各条件-5%やBD-5%の達成・収束は確認できていない。',
        '先に品質維持したcodec-visible joint occupancy変更のActual実現可能性を多数訓練系列で調査し、局所SLNE/階層情報が不足しているかablationする。',
        '現在Native archiveに局所SLNE featureは存在するが、標準Actorはglobal summaryだけを利用している。入力の改善を小規模に比較すべき。',
        '条件あたりの経験数を揃えた複数seed・固定Validation・最終未使用系列によるBD検証が必要。',
        'Step時間の大部分は実符号化・復号・品質測定。Network縮小だけで3秒になるという証拠はない。',
        'テスト合格数、別点群BDの結果、全実測値・処理時間・GPU/RSSは同梱JSON/XLSXと元ログを参照。',
        '', 'Source: '+str(opt.root), '既定方式は短期検証を通過した実験的改修であり、論文性能を保証する完成モデルとは扱わない。']
    conditioned=[r for r in data['validation'] if r['run']=='amount_conditioned_matched' and r['episode']==10]
    text += ['', '10. Amount条件付きWhereの追加比較（新規categoricalの標準に採用）',
        'pi(Amount,Where|state)=pi(Amount|state)*pi(Where|state,Amount)。3操作の選択AmountをWhere平均へ入力する。',
        '追加171パラメータ、合計7458。ゼロ初期化により既存初期重み・sampling乱数・初回編集点群が一致する。',
        'hard Amountを微分したことにはせず、条件付きNormalの正しい尤度を用いる。',
        '比較コマンド: python train.py --test_route 3 --simple_amount_conditioned_where False（独立Where）',
        '以下は同一seed・既存重み・訓練frame・Actual 60回の有限比較。全データ/長期/複数seedの検証ではない。']
    if conditioned:
        text += ['固定Validation D1 BD=%+.8f%%, D2 BD=%+.8f%%。'%(conditioned[0]['bd_d1'],conditioned[0]['bd_d2'])]
        text += ['AE=%d SR=%d: Actual %+.6f%%, D1差 %+.6f dB, D2差 %+.6f dB'%(r['ae'],r['sr'],r['actual'],r['d1_delta'],r['d2_delta']) for r in conditioned]
    else:text += ['最終Validation未完了。結果を実測済みと扱わない。']
    text += ['', '11. 既存BD評価コードによる独立測定',
        'categorical_matchedの60Step checkpointを別系列loot1100へ適用し、各RD点で個別推論。',
        '6推論・12実符号化/復号・12 MPEG PSNR測定が完了。D1 BD +4.76082724%、D2 BD +4.35975882%。',
        'これも改善未達。訓練Validationと系列・フレームが異なり、数値を混ぜない。',
        '法線はGTからOpen3D 0.17 KNN16で推定した診断条件。公式CTC法線での論文比較ではない。',
        'bd_final/results.xlsx と run_status.json が有効な結果。bd_diagnosticは途中のソース変更で無効化したpilotで成果に数えない。',
        '', '12. 原因を切り分ける追加Actual実験',
        'Native occupied geometryは6条件全てでGTを2^(AE+SR)で集約した座標と一致。座標対応の一律バグではなかった。',
        '既存0/1 phase観測を再利用し、step2/4を32回追加Actual計測。計76種類の有限training oracleはD1 BD -1.66292582%、D2 BD -1.88431112%。',
        'phaseは原点情報をserializeし、逆変換・decode後にGT比較。Networkが獲得した性能や、同じ微小編集予算での性能とは扱わない。訓練には導入していない。',
        'AE0/SR1の-5.426555% Planについて、主streamを固定し保存side countだけを6通り変えて再decode。全6件で同等D1のrate差は+8.01～+22.40%。',
        'D2だけは1件改善したがD1/D2平均では全件悪化。点数情報だけを変えても悪いcoarse配置を救済できなかった。',
        'これはdecoder-side oracleであり、Voxel操作として合法に実現できた/学習できたとは主張しない。',
        '', '13. 最終判定',
        '探索サポート・候補偏り・目的の不整合・推論checkpoint互換性への修正は検証した。',
        '一方、品質維持下で全条件Actual約-5%やBD-rate約-5%となる行動は確認できていない。未解決を解決済みにしない。',
        '次の性能課題は、編集後contextと局所SLNE/復号形状を含むcodec-visible配置の有効性。単純なloss倍率や操作数強制では補えない。',
        '標準Whereは候補特徴に対する線形係数による順位であり、任意の共同occupancy配置を直接生成する能力とは異なる。',
        'Native由来の有限合法候補集合は使うが、den6の完成Plan/操作率表やActual総当たりによる行動選択は使わない。',
        '60Stepのmatched比較で同品質の有利な訓練教師は1件のみ。Q/勾配の大きさだけでは、候補空間に存在しない品質保持行動を生み出せない。',
        '既知の行動が全てRD悪化ならno-opが有利になること自体は目的関数と整合する。no-opを禁止して見かけの符号量だけ改善しても解決ではない。',
        '', '14. 最終構成・Forward/Backward',
        'GT -> 条件(Voxel Size,AE,SR) -> 固定Native/実Baseline復号観測 -> 32次元状態と候補19特徴',
        ' -> categorical Amount(3操作同時) -> sampled Amount依存Where係数 -> NN scoreの順位と合法性検査 -> 1編集Plan',
        ' -> Actual encode/decode -> Original GT基準のC/G/D1/D2 -> 測定RD目的 -> score-function backward -> Adam。',
        '同じStepで全6条件や全Planを実圧縮しない。GT準備は未キャッシュ時/参照範囲不足時に別途Actualが必要で、これを0コストとは扱わない。',
        'q_mix(m)=(1-epsilon)*prod_i p_i(m_i)+epsilon*(0.5/K^3+0.5*1[m_Add=m_Prune]/K^2)。',
        'pi(m,w|s)=q_mix(m|s)*Normal(w;mu(s)+W_amount*(ratio(m)/max_ratio),sigma(s))。',
        'J=3*mean(R_D1,R_D2)+150*max(G-tau,0), R_d=100*(B_MINE/B_GT(q_MINE,d)-1)。',
        'Actor最小化：(J-J_noedit-V(s))*log pi / fixed_unit + 別途明示したReplay尤度回帰。',
        'Actual/CDF観測・硬い座標・離散Amountに偽のpathwise勾配は流さない。state-valueはfresh returnに対する独立回帰。',
        'matchedの勾配分解はCとRD補正の代数分解。各L2を単純に足して全勾配とみなしてはいけない。',
        '推論はevalでAmount argmax/Where平均のみ。保存済み訓練行動・Replay・最良Plan・RD bankは読まない。',
        '未知入力のNative/GT符号量/GT復号観測にはBaselineのcodec実行が必要であり、推論全体がMLP一回だけの時間という主張はしない。',
        '', '15. 計算時間',
        'Amount条件付け60Stepの最後12Step平均：全体4.4198s、Actual3.7116s、Network0.4331s、編集幾何0.2322s、学習0.0239s。',
        '最終の本番順6Step起動では初回23.00s、その後10.21～14.14s。異なるframe・codec cold start・共有負荷で変動する。',
        'これらを同一負荷の速度比較としては扱わない。大部分はcodec/復号品質評価で、3秒の達成は確認していない。',
        '標準Networkは7458パラメータだが、resident SparsePCGC GPUとGT/full-cloudメモリは別に必要。',
        '', '16. 変更ファイルと根拠',
        'models/modules/simple_conditional_policy.py:23 SimpleConditionalVoxelPolicy：Amount/Where・171重みadapter・条件付き尤度。',
        'models/modules/simple_categorical_action.py:12 CategoricalVoxelAction：joint mixtureのsample/log_probとReplay base policy尤度。',
        'models/utils/pointcloud/simple_candidate_sampling.py:10 signed_reservoir：Native gain帯の網羅。Actualとは呼ばない。',
        'models/utils/pointcloud/simple_voxel_observation.py:37 build_observation：合法候補と3つのBaseline復号品質特徴。',
        'models/utils/pointcloud/simple_voxel_execution.py:30 execute：共有順位・操作予算・競合/保護・1voxel Adjust制約。',
        'models/utils/training/simple_rd_learning.py:11/79 seed_training_references/policy_objective：訓練GT限定importと新目的。',
        'models/utils/training/simple_policy_learning.py:41 SimplePolicyLearning：on-policy/Replay分離、勾配/更新計測。',
        'models/utils/training/simple_training.py:164 run_simple_training：ルート3専用loop・revision・ログ。',
        'models/utils/training/simple_codec_context.py:13 SimpleCodecContext：同条件stream検査・Baseline復号cache。',
        'models/utils/config/args.py と training_route.py：ルート3のdefault/検査。models/network.pyのfactoryのみルート3分岐を追加。',
        'models/utils/testing/simple_inference.py と utils/bdrate/checkpoint_policy.py：旧/新checkpoint推論設定の復元。',
        'models/modules/simple_local_policy.py：未採用の局所Where比較用。既定経路は生成しない。',
        'experiments/以下の比較/集計/phase/countコード：独立研究のみ。tests/test_simple_*：数値契約・合法性・尤度・更新・export互換テスト。']
    if 'conditioned_bd_summary' in data:
        text += ['', '17. 最終Amount条件付きcheckpointの別系列BD再検証']
        text += ['run_status: '+json.dumps(data['conditioned_bd_status'],ensure_ascii=False)]
        text += [row['metric']+' BD-rate = '+str(row['bd_rate_percent'])+'%' for row in data['conditioned_bd_summary']['summary'] if row['cloud']=='DATASET_MEAN']
        text += ['6条件別推論、Baseline/MINE全12実符号化/復号、GT基準D1/D2。出力：bd_conditioned_final/results.xlsx。',
            '検証済みMPEG pc_error v0.13.4のrelease版を使用。旧bd_finalは同版のdebug binary。両者を実装の異なる品質指標とは扱わない。',
            '法線は同じGT推定法線で、公式CTCによる多数系列benchmarkではない。長期学習・複数seedでの性能は未検証。']
    (opt.out/'report.txt').write_text('\n'.join(text)+'\n')
    print(opt.out)


if __name__=='__main__':main()
