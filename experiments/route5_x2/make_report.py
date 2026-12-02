"""凍結した訓練・実復号成果物から最終報告を作成する。再訓練しない。"""
import argparse
import csv
import json
from pathlib import Path
import shutil
import sys
import numpy as np
from scipy.interpolate import PchipInterpolator

ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--final',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    summary=json.loads((args.final/'report/summary.json').read_text());completed=json.loads((args.run/'completed.json').read_text())
    configuration=json.loads((args.run/'config.json').read_text());baseline=json.loads((ROOT/'experiments/route5_x2/baseline.json').read_text())
    rows=[json.loads(s)for s in(args.run/'steps.jsonl').read_text().splitlines()]
    rows.insert(0,json.loads((Path(configuration['arguments']['route5_resume']).parent/'recovered_update.json').read_text()))
    views=[r['views'][0]for r in rows];rd=[json.loads(s)for s in(args.final/'rd/points.jsonl').read_text().splitlines()]
    diagnostic=json.loads((args.final/'best_sample/diagnostic.json').read_text())
    pilot=json.loads((args.run/'pilot.json').read_text())
    components=json.loads(Path('/data/maejima/log/20261202/route5_x2_gradient_components/components.json').read_text())
    for source in(args.final/'report').iterdir():
        if source.is_file():shutil.copyfile(source,out/source.name)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import FancyBboxPatch
    fig,ax=plt.subplots(figsize=(13,6));ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off')
    nodes=[(.02,.68,.15,.19,'Integer GT X0'),(.23,.68,.20,.19,'Shared hierarchical Encoder\nX0..X4, 7296 parameters'),
        (.50,.68,.21,.19,'Single Editing Policy\nK, Add/Prune split, events\n10816 parameters'),
        (.78,.68,.20,.19,'Legal integer Add/Prune\nUpdate sparse masks'),
        (.78,.19,.20,.20,'Actual SparsePCGC\nAE0/SR2, frozen, no grad'),
        (.49,.19,.23,.20,'C = 3 Rate[%] + 150 CD\nPhysical bits + edited CD'),
        (.23,.19,.20,.20,'Score-function gradient\nGlobal clip1 / Adam'),
        (.02,.19,.15,.20,'Fixed GT cache\nNative p / baseline bits')]
    for x,y,w,h,label in nodes:
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.008',facecolor='#eaf1fa',edgecolor='#425c7c'))
        ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=9)
    def arrow(a,b,red=False,style='-'):
        ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',color='#aa2535'if red else'#425c7c',linestyle=style,lw=1.4))
    for a,b in [((.17,.775),(.23,.775)),((.43,.775),(.50,.775)),((.71,.775),(.78,.775)),
        ((.88,.68),(.88,.39)),((.78,.29),(.72,.29)),((.49,.29),(.43,.29)),((.095,.68),(.095,.39)),((.17,.38),(.27,.68))]:arrow(a,b)
    ax.plot([.095,.095,.60],[.19,.12,.12],color='#425c7c',lw=1.2);arrow((.60,.12),(.60,.19))
    ax.text(.40,.125,'Cached baseline bits',ha='center',fontsize=8)
    arrow((.33,.39),(.33,.68),True,'--');arrow((.40,.39),(.60,.68),True,'--')
    ax.text(.50,.94,'Red dashed: grad log pi only; no coordinate / codec backward',ha='center',fontsize=9,color='#aa2535')
    ax.text(.50,.06,'Actual reward evaluates the completed joint Plan; fixed Native p is not edited-context p.',ha='center',fontsize=10)
    fig.tight_layout();fig.savefig(out/'architecture.png',dpi=170);fig.savefig(out/'architecture.svg');plt.close(fig)
    # 全点を保持し、3点PCHIPの範囲内だけで同一品質の点比較を診断する。
    matched=[]
    for source in configuration['split']['test']:
        anchor=[r for r in rd if r['source']==source and r['method']=='GT']
        for metric in ('d1','d2'):
            key='sparsepcgc_decoded_'+metric+'_psnr';a=sorted(anchor,key=lambda r:r[key]);x=np.array([r[key]for r in a]);y=np.log10([r['bits']for r in a])
            if np.any(np.diff(x)<=0)or np.any(np.diff(y)<=0):raise ValueError('非単調なGT点を自動補正しない')
            fit=PchipInterpolator(x,y,extrapolate=False)
            for r in[r for r in rd if r['source']==source and r['method']!='GT']:
                q=r[key];in_range=x[0]<=q<=x[-1];b=float(10**fit(q))if in_range else None
                gt=next(g for g in anchor if g['voxel_size']==r['voxel_size'])
                matched.append(dict(source=source,method=r['method'],voxel_size=r['voxel_size'],metric=metric,
                    bits=r['bits'],baseline_bits=gt['bits'],PSNR=q,PSNR_delta=q-gt[key],
                    same_condition_rate=100*(r['bits']/gt['bits']-1),matched_quality_baseline_bits=b,
                    matched_quality_rate=100*(r['bits']/b-1)if in_range else None,
                    status='3点PCHIP・同一品質の点診断。BD-rateではない'if in_range else'補間範囲外：外挿しない'))
    save_json(out/'matched_quality_diagnostic.json',matched)
    with(out/'matched_quality_diagnostic.csv').open('x')as f:
        writer=csv.DictWriter(f,fieldnames=list(matched[0]));writer.writeheader();writer.writerows(matched)
    import openpyxl
    book=openpyxl.load_workbook(out/'results.xlsx');ws=book.create_sheet('Matched_quality_diagnostic');keys=list(matched[0]);ws.append(keys)
    for r in matched:ws.append([r[k]for k in keys])
    # 出力先はこの報告用の新規コピー。元Excelを上書きしない。
    book.save(out/'results_with_matched_quality.xlsx')
    resources=[json.loads(s)for s in(args.run/'resources.jsonl').read_text().splitlines()];gpus=[]
    worker_pid=str(json.loads((args.run/'worker_process.json').read_text())['worker_pid'])
    for r in resources:
        for line in r['gpu_processes'].splitlines():
            pid,memory=line.split(',')
            if pid.strip()==worker_pid:gpus.append(int(memory))
    data=dict(summary=summary,best_checkpoint=completed['best_checkpoint'],
        native_GPU_sampled_peak_MiB=max(gpus),sampling_seconds=5,
        CPU_HWM_MiB=max(int(r['status']['VmHWM'].split()[0])/1024 for r in resources),
        mean_Actual_seconds=float(np.mean([v['actual_seconds']for v in views])),
        exhausted_plans=sum(v['exhausted']for v in views),rejected_sampled_edits=sum(v['operations']['rejected_sampled_edits']for v in views),
        max_decisions=max(v['decisions']for v in views),budget_charge_all_equal=all(v['requested_budget']==v['operations']['realized_charge']for v in views),
        initial_Keep_probability=views[0]['Keep_probability'],final_Keep_probability=views[-1]['Keep_probability'],
        initial_normalized_budget_entropy=float(-np.sum(np.array(views[0]['budget_probabilities'])*np.log(views[0]['budget_probabilities']))/np.log(len(views[0]['budget_probabilities']))),
        final_normalized_budget_entropy=float(-np.sum(np.array(views[-1]['budget_probabilities'])*np.log(views[-1]['budget_probabilities']))/np.log(len(views[-1]['budget_probabilities']))))
    save_json(out/'final_facts.json',data)
    d=diagnostic['original_record'];q=diagnostic['quality'];rate_min=summary['rate_min'];p1=pilot['results']['1'];p2=pilot['results']['2']
    lines=[
        'Route5 X2構造対応新方式：実装・128更新・凍結Actual評価（2026-12-02）',
        '開始HEAD: '+baseline['head'],
        '結論：実装と学習経路は動作したが、性能目標は未達。今回の方式を性能改善済みとして採用しない。',
        '128更新後も固定ValidationはKeep。512更新へ延長せず、9点BD-rateにも進まない。',
        '以下の代表3点RD評価をBD-rate値へ読み替えない。独立Testで再調整しない。','',
        '1. 構成と旧経路の保護',
        '  整数X0 -> X0..X4 Hierarchical Sparse Encoder -> 単一共有Editing Policy',
        '    -> 予算K -> Add/Prune配分 -> X2/SR候補 -> 合法な小bundleの確率選択',
        '    -> 選択後X1..X4 mask/共有祖先/ΔNを更新 -> Add/Prune合成',
        '    -> 完成PlanのActual総bits + 編集CD -> score-function勾配 -> clip/Adam',
        '  Encoder7296 + Policy10816 = 18112 parameters。Adjust・Critic・Surrogate・BCEなし。',
        '  Encoderは共有MLPと親子/26近傍の疎なmean集約であり、新規のMinkowski CNNではない。',
        '  Encoder stem:59->32/GELU/LayerNorm, upward:64->32/GELU/LayerNorm, fusion:96->32/GELU/LayerNorm。',
        '  各階層[N_l,32]、global[1,5,32]。Policy入力は局所160+global160+記述16=336。',
        '  Policy: Linear336->32, GELU, Linear32->1(biasなし)。同じMLPを全選択に使う。',
        '  学習済みembeddingはStepごとに再計算。固定GTの整数階層・近傍index・Native観測だけ再利用。',
        '  旧Route1～4と旧Route5 Phase1～2.6を保持。既存ファイルの編集はdispatcherの4行分岐だけ。',
        '  新方式は --test_route 5 --route5-design x2 を明示したときのみ有効。','',
        '2. 候補と実行の定義',
        '  X2空セルAdd：既存X3内の空X2へ、保持GT anchorの空6近傍X0を1個追加。',
        '  共有X4内では最大8セルのAdd bundleも用いる。X2 Pruneは必要な子X0全個を削除。',
        '  SR Addは既存X2内、SR PruneはX2を残す単点候補として少数維持する。',
        '  Native GT確率帯を候補被覆に利用するが、良否の順位を固定して採択しない。',
        '  未観測の新X3を生成するAddは新方式の既定候補から除外。全合法Voxel空間の探索ではない。',
        '  予算上限floor(0.006*N0)。既存multiscale予算にKeep=0を含む。',
        '  Add配分は0,1/8,1/4,1/2,3/4,1をKに掛けた整数の重複を除いて確率選択。Prune=K-Add。',
        '  Add後の状態をPruneへ渡す因果的な一つのPlan。別々にActual最適化して足す方式ではない。',
        '  実X0個数を課金。bbox保護、重複、anchor削除、操作競合をsampling前にmaskする。',
        f"  実測：予算=実編集数は全128件で{data['budget_charge_all_equal']}、候補枯渇{data['exhausted_plans']}、合成棄却{data['rejected_sampled_edits']}件。",
        f"  decision数最大{data['max_decisions']}。旧256上限/stopによるAmount抑制はないが、列は依然長い。",
        '  更新するのは整数mask/ΔN等の16次元記述。GT Encoder埋込みとNative pは編集後pへ再計算しない。',
        '  完成Planの階層は全再計算して差分を保存。SOPAの編集後ContextはActualで評価する。','',
        '3. 目的関数・勾配・比較学習',
        '  R = 100*(B_MINE/B_GT-1)。Bはmain+sideの実ファイル総bytes*8。',
        '  CD = mean_x min_y ||x-y||^2 + mean_y min_x ||y-x||^2（元GTと編集後MINE、整数格子）。',
        '  C = 3*R + 150*CD。符号量削減時R<0。復号PSNRはこのCDと異なる。',
        '  単一Plan：g=(C-b_frame)*grad_theta log pi_theta(a|GT)。bは現在action前のframe別EMA。',
        '  独立2 Plan：g=(C1-C2)/2*(grad log pi1-grad log pi2)。他方の独立actionをbaselineにする。',
        '  log piは予算・配分・履歴依存の合法候補softmaxの各正確な対数確率の和。',
        '  Actual/整数合成/CD値は非微分。通常の座標逆伝播やSTEと混同しない。',
        '  Encoder/Policy全parameterをAdamへ登録。lr=3e-4、global clip L2=1。勾配置換/二重加算なし。',
        f"  予備比較4更新/方式：単一分散{p1['raw_gradient_trace_variance']:.8g}、2 Plan分散{p2['raw_gradient_trace_variance']:.8g}。",
        f"  Actual回数換算では2 Planが約{p1['raw_gradient_trace_variance']/(2*p2['raw_gradient_trace_variance']):.3f}倍低分散。負Rate発見率は25%対12.5%（いずれも1件）。",
        '  事前条件の両方を満たさず1 Planを保持。4標本の結果で統計的な優劣は確定しない。',
        '  2 Planの分散低減は有望だが、Actor性能改善を確認したわけではない。','',
        '4. 訓練条件と実績',
        '  AE0/SR2/voxel1、seed42新規初期化。CPU Network + CUDA Native。',
        '  Train: longdress1055/1056, loot1004/1005, soldier0539/0540, redandblack1455/1456。各16回。',
        '  Validation: longdress1081, loot1030, soldier0566, redandblack1480。',
        '  Test: longdress1191, loot1140, soldier0676, redandblack1590。入力hash重複なし。',
        '  1初回更新の厳密回復+127継続更新=128。予備8更新は本訓練に含めない。',
        f"  Actual R平均 {summary['rate_mean']:+.9f}%、最良 {rate_min:+.9f}%、負Rate 2/128、Keep5/128。",
        f"  編集CD平均 {float(np.mean([v['CD']for v in views])):.12g}、clip率 {summary['clip_fraction']*100:.5f}%。",
        f"  Keep確率 初回{data['initial_Keep_probability']:.9f} -> 最終{data['final_Keep_probability']:.9f}。",
        f"  予算分布の正規化entropy 初回{data['initial_normalized_budget_entropy']:.9f} -> 最終{data['final_normalized_budget_entropy']:.9f}。",
        '  greedyはKeepでも、samplingがKeepへ確率1で崩壊したわけではない。収束成功とも判断しない。',
        '  平均Rは1～32/33～64/65～96/97～128で次の通り：',
        '    '+', '.join('%+.9f%%'%np.mean([v['rate_percent']for v in views[i:i+32]])for i in range(0,128,32)),
        '  平均曲線の低下だけでは学習成功としない。Validationは全checkでRate/CD/PSNR差0（Keep）。',
        '  最良checkpointはValidation目的関数の最小値、同値なら最新を選ぶ。学習sample最小値では選ばない。',
        '  '+completed['best_checkpoint'],'',
        '5. 最良学習sampleの診断（通常推論・Testとは別の事後最良選択）',
        f"  loot1004: GT{d['GT_bits']} -> MINE{diagnostic['reencoded_bits']} bits、再encode一致={diagnostic['reencode_bits_equal']}。",
        f"  Add2/Prune2、CD={diagnostic['CD']:.12g}。全N0～N4の個数は同じ。",
        '  X0/X1/X2は各2セル追加・2セル削除、X3の共通parent child maskが4個変化。',
        f"  編集後SOPA整数CDF NLL差 {diagnostic['integer_CDF_NLL_delta']:+.9f} bits、物理総bits差−8。",
        '  Phase2.6の別の−8bit例と混同しない。今回はNLLも改善し、丸めだけでは説明できない。',
        f"  D1 {q['GT']['sparsepcgc_decoded_d1_psnr']:.4f}->{q['MINE']['sparsepcgc_decoded_d1_psnr']:.4f} dB、D2 {q['GT']['sparsepcgc_decoded_d2_psnr']:.4f}->{q['MINE']['sparsepcgc_decoded_d2_psnr']:.4f} dB。",
        '  品質は微小に低下しており、大幅改善・品質維持の達成例とは扱わない。',
        '  同じGTでRate<=−10%には33952bits以下が必要。現状37720からさらに3768bits不足。','',
        '6. 根本的な制約の実測',
        '  Step3（6370編集/2066選択）のPolicy勾配L2：予算3.35194、配分4.99756、位置列2828.82194。',
        '  Encoder：予算0.26760、位置列1205.33963。全体L2約3074.85、clip1。',
        '  位置列と全勾配のcosineは約0.999998。共有MLP更新が位置列に強く支配される。',
        '  正確なlog確率であっても、長列へ一つのActual信号を返す分散・credit assignmentは解消しない。',
        '  Amount勾配を単純増幅/均等化する解決は採用しない。components.jsonにRMS/clip後/方向を保存。',
        '  Step27はX2を447セル減らしてもR=+2.754821%。Node数削減を報酬にしない判断は妥当。',
        '  編集途中のNative確率は再計算しないため、GT pだけでは編集相互作用を予測できない。',
        '  編集CDはSRの最終復号品質を直接学習しない。今回の小CD・微小PSNR低下もその一例。',
        '  この有限候補/seed/128更新での未達であり、全合法空間で−10%が不可能という証明ではない。','',
        '7. Actual代表3点RD（9点の全域BD-rateではない）',
        '  voxel1/1.5/2。各条件で別NN推論。Original GTがPSNR参照・bpp分母。',
        '  GT/MINEともNative unit gridでAE0/SR2、sideの64bit voxel fieldにvをserializeする。',
        '  decode世界座標=(q_hat+ref)*v。unit decodedにはrefを復元済み。二重量子化なし。',
        '  実際にはunit decodedへref復元済みなので評価runnerでvを1回掛けるだけ。',
        '  全点をNativeで実復号し尺度逆変換して評価。独立decoder二重対照は代表v1.5の1件。',
        '  この対照はmain/side/Codec重みだけで復号集合一致を確認（GT/Plan/NNなし）。全streamの独立再decodeは未実施。',
        '  mainは算術block+header+最粗座標、side584bits（AE0/SR2）。推定NLLと混同しない。',
        '  MPEG pc_error v0.13.4、peak/resolution1023、dropdups2、Original GT Open3D KNN16推定法線。',
        '  公式CTC normalsとは異なり、先行論文との同一評価条件の優劣を断定しない。',
        '  旧Route4=42.pth/全Add-Prune-Adjust/CPU推論。旧GPUログの完全再現を主張しない。',
        '  Test各点：source | voxel | GT bits | Route5 bits | Route4 bits | old D1差 | old D2差',
    ]
    for source in configuration['split']['test']:
        for voxel in(1.,1.5,2.):
            panel={r['method']:r for r in rd if r['source']==source and r['voxel_size']==voxel};gt=panel['GT'];old=panel['Route4_42'];new=panel['Route5']
            lines.append('  %s | %s | %d | %d | %d | %+.4f | %+.4f'%(Path(source).stem,voxel,gt['bits'],new['bits'],old['bits'],old['sparsepcgc_decoded_d1_psnr']-gt['sparsepcgc_decoded_d1_psnr'],old['sparsepcgc_decoded_d2_psnr']-gt['sparsepcgc_decoded_d2_psnr']))
    lines +=[
        '  Route5とGTの一致判定（bits/D1/D2）: '+str(all(
            r['bits']==next(g for g in rd if g['source']==r['source']and g['voxel_size']==r['voxel_size']and g['method']=='GT')['bits']and
            all(r['sparsepcgc_decoded_'+m+'_psnr']==next(g for g in rd if g['source']==r['source']and g['voxel_size']==r['voxel_size']and g['method']=='GT')['sparsepcgc_decoded_'+m+'_psnr']for m in ('d1','d2'))
            for r in rd if r['method']=='Route5')),
        '  GT一致は無編集性能であり、改善ではない。9点の実測BD-rateは未測定。',
        '  matched_quality_diagnostic.csvは3点PCHIPの点診断。外挿・PSNR丸め・RD点除外なし。',
        '  この診断値をBD-rateや先行論文超えの証拠として使用しない。','',
        '8. 計算コスト・再現性・失敗と回復',
        f"  平均Step内部 {summary['mean_step_seconds']:.6f}s、Actual部分平均{data['mean_Actual_seconds']:.6f}s。",
        f"  再開run全体{summary['resumed_run_wall_seconds']:.3f}s / 新規127更新 = {summary['resumed_run_wall_seconds_per_update']:.6f}s/更新。",
        '  後者は固定GT読出し・初期/定期Validation・保存を含む。3秒を達成したとは報告しない。',
        f"  CPU process HWM約{data['CPU_HWM_MiB']:.3f}MiB。Native GPU5秒サンプル最大{data['native_GPU_sampled_peak_MiB']}MiB（瞬間最大保証なし）。",
        '  NetworkはCPU。軽量parameter数でも全Voxel特徴と最大2106選択の列が時間/メモリを使う。',
        '  共有A6000で他processが40902MiB（約39.94GiB）を使用。遅さを他利用者だけの責任とは判断しない。',
        '  初回runはSR復号GPU OOMで本訓練0更新停止。新workerは未使用CUDA予約領域だけ返却。',
        '  対照：総bits/NLL/復号集合一致。全算術blockも一致。差は最粗座標の格納順序だけ。',
        '  次のrunは保存判定の変数名衝突で初回更新後停止。ループ変数を修正しrunner/再開テスト追加。',
        '  初回更新は元checkpoint/RNGから、入力hash・選択確率・勾配/更新統計の完全一致を確認して再構成。',
        '  新規Actualなし。異なる方策への過去教師流用ではない。以後毎更新checkpointを保存。',
        '  checkpointにはmodel/Adam/乱数/条件/候補version/Native重みhash/データ分割を保存。',
        '  source_snapshotも保存。診断用trace_scoresは既定無効で、既存軌跡の完全一致を確認。','',
        '9. 検証・既存保護',
        '  既存174（172本体+独立2）と新7テスト、合計181合格。',
        '  勾配全parameter有限・非ゼロのfixture、合法Add/Prune、多操作mask再計算、確率式、保存再開を検証。',
        '  2更新保存+1更新再開と3更新連続の全model Tensor/Generatorがbit一致。合成fixtureはActual性能へ数えない。',
        '  保存済み12GTでNative N0/N1保存数とX2座標集合が全一致。入力hash分割の交差0。',
        '  Route1～4の初期state/buffer・ゼロ編集・既存Where勾配/Adam更新を旧sourceと照合。',
        '  保護hash差分は意図したRoute5 dispatcherだけ。Native source/weightsと旧checkpointを保持。',
        '  旧RouteのFull Actual長期訓練を再実行して同じ曲線を確認したわけではない。','',
        '10. 次に必要な最小修正案（今回は実装・追加長期訓練しない）',
        '  (a) 共有K/配分を条件とした独立2列を使い、共通予算の勾配と位置列の差分勾配を分離して低分散化する。',
        '      g=(mean(C1,C2)-b(GT))*grad log pi(K,A|GT)',
        '        +(C1-C2)/2*(grad log pi(e1|K,A,GT)-grad log pi(e2|K,A,GT))。',
        '      条件付き独立性と共通予算の補正項を維持する。単純な位置勾配/Tの縮小は目的を変えるため行わない。',
        '  (b) 今回実在したX2セル置換をAdd/Prune混合bundleとして被覆し、必要な選択列を短くする。',
        '      同予算・同Actual回数で有効Planの頻度とCD/復号品質を先に比較。固定NLL順位採択は避ける。',
        '  (c) 予算tokenの特徴感度と、編集後の局所mask/近傍特徴更新を検証。大型Attention/Criticを先に増設しない。',
        '  (d) Rate+編集CDだけで復号RDを保証できないため、最終採用には実復号Validation/RDの改善が必要。',
        '  上記は提案であり、性能改善が実証された修正として扱わない。','',
        '11. 成果物・主要ソース',
        '  route5_x2_policy.py: 単一共有MLPで予算/配分/合法逐次選択。',
        '  route5_x2_actions.py: X2/SR候補、整数mask更新、既存execute_planへの合法合成。',
        '  route5_x2_runtime.py: 固定観測cache、Actual/CD評価、score-function更新、保存再開。',
        '  route5_x2_training.py: 明示CLI、固定分割、予備比較、訓練/Validation/checkpoint選定。',
        '  route5_x2_actual.py: 既存Native workerの再利用と未使用CUDA予約メモリ返却。',
        '  test_route5_x2.py: 合法性/階層更新/全parameter勾配/再開/尺度serializeの7テスト。',
        '  experiments/route5_x2/: 独立診断、旧推論比較、Actual RD、集計/Excel/図/報告生成。',
        '  本訓練: '+str(args.run),
        '  Actual代表3点/独立decoder/最良sample: '+str(args.final),
        '  学習曲線 learning.png、代表RD図 test_RD_representative_points.png、全精度CSV/JSON、Excelを同梱。',
        '  results_with_matched_quality.xlsxは元Excelを変更しない追加sheet付きの新規コピー。',
        '  再現コマンドは親ディレクトリのREADME.txt。入力データ/Nativeモデルは既存環境が必要。',
    ]
    references=[('models/modules/route5_x2_policy.py','def act_x2'),('models/utils/pointcloud/route5_x2_actions.py','def prepare_universe'),
        ('models/utils/pointcloud/route5_x2_actions.py','def candidates'),('models/utils/pointcloud/route5_x2_actions.py','class SparseEditState'),
        ('models/utils/pointcloud/route5_x2_actions.py','def synthesize'),('models/utils/training/route5_x2_runtime.py','def evaluate_plan'),
        ('models/utils/training/route5_x2_runtime.py','class X2Learner'),('models/utils/training/route5_x2_runtime.py','def save_state'),
        ('models/utils/training/route5_x2_training.py','def main'),('utils/bdrate/route5_x2_actual.py','class X2ActualCodec'),
        ('utils/bdrate/route5_x2_actual.py','def worker'),('experiments/route5_x2/evaluate_rd.py','def physical_stream')]
    for file,needle in references:
        line=next(i for i,s in enumerate((ROOT/file).read_text().splitlines(),1)if needle in s);lines.append('  %s:%d %s'%(file,line,needle))
    (out/'REPORT.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    save_json(out/'manifest.json',{str(p.name):sha256(p)for p in sorted(out.iterdir())if p.is_file()})
    print('FINAL REPORT',out/'REPORT.txt',flush=True)


if __name__=='__main__':main()
