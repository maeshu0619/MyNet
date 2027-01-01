"""Finalize only completed measured R46 runs; no training or result editing."""
import csv,json,hashlib,statistics,datetime,re,subprocess
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from reports.report46_route12_final.analyze import summarize,initial_equivalence
from reports.report46_route12_final.scorer_audit import audit
R=Path(__file__).resolve().parent;REPO=R.parents[1]
ROOT=Path('/data/maejima/log/20270101/MyNet_train')
RUNS={k:ROOT/n for k,n in dict(A='000110',B='000152',D='003649',E='010141',F='012632').items()}
C=Path('/data/maejima/log/20261231/MyNet_train/195607')
results={};checks={};rows=[];frames=[]
for key,root in RUNS.items():
 h=json.loads((root/'history.json').read_text());v=json.loads((root/'validation_history.json').read_text());assert len(h)==8 and v[-1]['curve']==8
 s=summarize(root);s['scorer_same_input']=audit(root);s['initial_equivalence']=initial_equivalence(root,C)
 assert s['initial_equivalence']['count']==63 and s['initial_equivalence']['all_equal']
 points=[p for i in range(1,9) for p in json.loads((root/f'curve_{i:06d}.json').read_text())['points']]
 assert all(p['n0']==p['first_n0'] and p['n1']==p['first_n1'] for p in points)
 assert all(r['valid'] for r in h) and all(r['valid'] for r in v)
 assert all(r['trainable']==508102 for r in h) if key!='B' else all(r['updated']==0 for r in h)
 for p in root.glob('*.png'):
  with Image.open(p) as im:im.verify()
 before=torch.load(root/'initial.pth',map_location='cpu');after=torch.load(root/'latest.pth',map_location='cpu');best=torch.load(root/'best.pth',map_location='cpu')
 if key=='B':
  assert all(torch.equal(x,after['model'][n]) for n,x in before['model'].items())
  assert all(torch.equal(x,after['observer'][n]) for n,x in before['observer'].items())
 s.update(actual_total=json.loads((root/'actual_budget.json').read_text())['used'] if (root/'actual_budget.json').exists() else 0,
  best_curve=len(best['records']),training_mean_seconds=statistics.mean(r['update_seconds'] for r in h),
  training_median_seconds=statistics.median(r['update_seconds'] for r in h),training_p95_seconds=float(np.percentile([r['update_seconds'] for r in h],95)),
  scorer_extra_updates=sum(r.get('scorer_refit',{}).get('extra_steps',0) for r in h),
  observer_logp_trials=sum(p.get('observer_sampled',False) for p in points))
 results[key]=s
 rows.append(dict(arm=key,root=str(root),d1=v[-1]['d1'],d2=v[-1]['d2'],j_bd=v[-1]['j_bd'],best_curve=s['best_curve'],actual_new=s['actual_total'],training_seconds=s['training_seconds'],mean_curve_seconds=s['training_mean_seconds'],median_curve_seconds=s['training_median_seconds'],p95_curve_seconds=s['training_p95_seconds'],scorer_extra_updates=s['scorer_extra_updates']))
 for z in v[-1]['series']:frames.append(dict(arm=key,series=z['series'],d1=z['d1'],d2=z['d2'],j_bd=z['j_bd']))
 (R/(key+'_scorer_audit.json')).write_text(json.dumps(s['scorer_same_input'],indent=2))
for name,data in [('comparison_results.csv',rows),('per_frame_results.csv',frames)]:
 with (R/name).open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data)
(R/'final_results.json').write_text(json.dumps(results,indent=2))
for file in ['protected_before.json','protected_assets_before.json']:
 old=json.loads((R/file).read_text());changed=[p for p,x in old.items() if hashlib.sha256((REPO/p if not Path(p).is_absolute() else Path(p)).read_bytes()).hexdigest()!=x]
 assert not changed,changed;checks[file]=dict(files=len(old),changed=changed)
checks['tracked_diff_unchanged']=subprocess.check_output(['git','diff'],cwd=REPO,text=True)==(R/'git_before.txt').read_text();checks['current_git_head']=subprocess.check_output(['git','rev-parse','HEAD'],cwd=REPO,text=True).strip()
checks.update(initial_equal_points=315,additional_count_preservation_points=360,all_curves_valid=40,all_models_best_initial=all(s['best_curve']==0 for s in results.values()),uninterrupted_vs_resume_training_trajectory='Not newly run; exact restored states verified separately')
(R/'final_integrity.json').write_text(json.dumps(checks,indent=2))
initial=json.loads((C/'validation_history.json').read_text())[0]
qualification=dict(formal_go=False,reason='All four new learning variants worsen both greedy development axes versus initialization; no evidence for late stability or target achievement.',initial={k:initial[k] for k in ['d1','d2','j_bd']},runs={k:s['validation'][-1] for k,s in results.items()},independent_test_used=False,existing_report44_best_used_for_new_initialization=False,initial_ancestor='Route10 frozen_candidate/route10_000016.pth and observations_42.pth; inherited editing skill, not random initialization')
(R/'qualification_assessment.json').write_text(json.dumps(qualification,indent=2))
labels={'A':'履歴Baseline＋層別LR＋採択境界学習','B':'同一探索・重み固定','D':'A＋Scorer反復8回','E':'D＋温度1.35倍','F':'D＋BD利得重み付き補助'}
table='\n'.join(f"|{k}：{labels[k]}|{s['validation'][-1]['d1']:.6f}|{s['validation'][-1]['d2']:.6f}|{s['best_curve']}|{s['actual_total']}|" for k,s in results.items())
times='\n'.join(f"|{k}|{s['training_seconds']/60:.2f}|{s['training_mean_seconds']:.2f}|{s['training_median_seconds']:.2f}|{s['training_p95_seconds']:.2f}|" for k,s in results.items())
text=f'''# Report46：最終訓練設計の比較と提出判定

判定：**正式長期訓練 NO-GO。要求された改善・安定収束は未達。** 実装・回帰・上限付き実測比較を完了したが、新方式を正式採用しない。既存bestは保護し、比較専用として扱う。新しい長期訓練は開始していない。

## 1. 実測結果

すべてhybrid、同じ初期重み、seed247、訓練loot1102/redandblack1650/david0054、9幅、horizon32、各8曲線/72 Training Steps。学習4方式32曲線＋固定対照8曲線＝計40曲線を回収。開発4はモデル/設定選定に使った8iフレームで独立Testではない。

初期：D1 **−3.536262%**、D2 **−4.406932%**。既存Report44/45 best8：**−3.543678% / −4.439479%**。既存最終32：−3.517404% / −4.379558%。既存bestの優位性は失っていないが、新規学習による再獲得・安定維持を達成したとはいえない。

|方式|8更新後D1 %|8更新後D2 %|Run内best曲線|新規Actual総数|
|---|---:|---:|---:|---:|
{table}

全新学習方式が両軸で初期より悪化した。各Runのbest.pthは初期を維持している。A4も−3.532672/−4.404728で悪化。都合のよい途中値や損失を成功扱いにしない。系列別は`per_frame_results.csv`、比較図は`comparison/Greedy_comparison.png`。Bの初期/4/8はすべて完全一致し、重み・bufferも不変だった。

## 2. 問題と実際の変更

- 位置試行数と低温度：旧curve3のq1.25では信用約0.48055、観測log確率約−3723。数百の潜在試行に同じ条件別信用を配るためscore推定量が大きい。Aでもhead生勾配最大14608.66、7/8曲線でclip。Head相対更新量は約1/10にしたが、分散自体の解消を証明していない。
- `learning.py`：過去完了曲線のみのフレーム/q/外生探索コイン別EMA Baseline、ScorerのKeep境界・順位補助、Scorer別LR、全期間学習可能なcosine LRを実装。Baselineは現在値を読む前に更新しない。6曲線時点の履歴使用は8/54条件と疎で、短期では効果が限られる。
- `calibrated.py`：同じ実測教師へのScorer専用追加7更新。古いPGを使わず追加Codec0。Actorの重みとAdam時計を動かさない。Dでは同じ候補入力上でRMSE .455020→.429569、優良候補見逃し18→14/47、採択変更7/48となったが、誤陽性4→7/49、順位110/144は改善せず、greedy BDも悪化した。
- Dの変更判断の条件付き一qコスト差は計+.0190566ppで、良い採択の増加以上に悪い採択の損失が大きい。これは診断用の周辺差であり、足し合わせた値を正式BDとは呼ばない。
- `cost_sensitive.py`：実測利得の大きさでsign/順位補助を重み付け。主BD報酬・log確率は変えていない。Fも改善しなかったので採用しない。補助損失の数値を方式間で比較して成功とはいわない。
- Eはepsilon .26のまま温度だけ1.35倍。操作量の標準偏差は同じ。新たな物理評価245件を伴う多様化は得たがgreedy性能は悪化。初期の探索中BDが悪いという理由で除外せず、8曲線完了後に判定した。Eの訓練中平均について温度1.0のBを同条件対照とは扱わない。

同一局所状態の教師は114反復群中83群で量が変わったが符号反転は0だった。9点の非線形文脈による教師変動は存在する一方、それだけが誤採択の原因とは証明していない。Scorerの回帰改善、全群の重み更新、候補多様性の増加のいずれも、最終BD改善の代替証拠にはならなかった。

## 3. 維持したNetworkと学習の意味

前処理644,062要素中508,102要素、78.8902%。観測Encoder432,096、Adapter2,344、操作head56,064、基本6群、追加Actor774/Scorer626を維持。未使用Root672、観測別モード135,288は固定。参照コピー/buffer/外部Codecは別集計。各曲線で全要素が非ゼロ勾配や実更新を受ける意味ではない。

基本・追加Actor・観測は実測BDからのPG、Scorerは実測BD教師による補助学習。Scorer主PGは0であり隠さない。各群の登録/主目的/補助/clip後勾配/相対更新はRunの`Module_updates.csv`とJSON。全期間の学習範囲を減らさず、後半に重みを置換する処理もない。後半の新学習率減衰は境界テストをしたが、今回の新方式は8曲線で不採用のため実測による後半安定性は未確認。

研究目的・観測値・最適化Lossは別である。

\\[
J_{{BD}}=(B_1+B_2)/4+\\max(B_1,B_2)/2,\\quad
L_{{PG}}=\\sum_q[(A_q^1-b_q^1)\\log p_q^1+(A_q^2-b_q^2)\\log p_q^2].
\\]

Actual Codecは微分せず、実測9点のcostをscore-function信用に使う。PG Lossの単調減少を強制しない。単点Jは診断。Dの損失/反復回数は`CALIBRATION_README.md`、Fの重みは`cost_plan.json`。Scorer反復は64回/8曲線であり、64曲線と数えない。

## 4. 初期値の由来とbestの扱い

今回回収したRunの初期編集Checkpointは`/data/maejima/log/independent_experiments/route10_20261218/frozen_candidate/route10_000016.pth`、SHA256 `d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232`。観測42.pthは`4bf0b0108ef1a50ae941f16cb3c5f28fdee1f8df648d9b5bcd9112df70aa0667`。**過去のRoute10の編集能力を継承した微調整であり、ランダム初期から今回の圧縮改善全体を獲得したわけではない。** 祖先の全学習データ履歴は未確認部分が残る（C5/No.20）。

Report44/45のbest8の重み・正解Planは、新Runの初期値、教師、途中置換に使っていない。物理キャッシュは現在生成した入力集合とGT/Codec/品質契約が一致する測定だけを再利用し、bestという評価ラベルや過去の最良Planを選択に使わない。ただし初期原本自体が過去Route10の16更新モデルである。最新指示の「既存best禁止」を歴代Route10のモデルまで含める場合、現初期値も承認済みとはみなせず、初期値の再確定が必要。以後の新規訓練は開始していない。

## 5. 回帰・再現・データ

- 全5方式315条件の更新0で候補順序/予測/Plan/N0N1/streams/decoded/D1/D2が旧Runと一致。同一契約のキャッシュ再利用であり全件の新規再符号化を主張しない。
- 全40主曲線と開発評価が有効。追加編集のN0/N1保持は360/360点。全Runで9 PNGを検査。
- 45件の最終回帰テスト合格。A最初の曲線は旧Cと物理出力・全11群の主PGハッシュ一致。
- A/Fの実CLI復元でmodel/observer/Optimizer/段階/履歴/Baseline/参照/RNG等15項目一致。追加学習0/Actual0、重みと学習履歴は不変。新revisionの連続対中断後の全軌跡を二重実行したという主張ではない。
- 未登録4096点PLYからF latestによる編集・圧縮・復号を実行。訓練lootの間引きによる入口試験であり、独立した未知系列汎化の証拠ではない。
- `export_rd.py`でC0/C8/C32/A8/D8の各4曲線・72 native+selected行を出力し、物理byte合算/sideheaderとstrict Akima/PCHIP再計算一致。E/F/Bも同じ出力入口で再生成できる。所在は`rd_export_index.json`。
- 既存108ソースと旧Run7資産のhash、作業中にGit HEAD/index状態が変化したため生のtracked差分一致は不成立だが、保護対象のファイル内容はhash一致。こちらからcommit/stage/resetは行っていない。False/Route10/従来Route12を変更せず、Push/既存データ削除なし。待機中の自分の診断D0だけを0曲線で停止し、教師なし反復の境界処理を修正して別Runでやり直した。失敗起動記録は保持。

## 6. 時間・ログ・コマンド

|方式|訓練収集/更新計 分|曲線平均秒|中央値秒|p95秒|
|---|---:|---:|---:|---:|
{times}

起動・開発評価・GPU待ち・PNGは上表に含めない。cache温度や新規Actual数が異なるため、D/FがAより速いことをアルゴリズムの公平な高速化率とは主張しない。GPU待機を含むRun開始〜終了は別である。`resource_samples*.csv`は15秒周期で自分の実験親子processを記録。sum RSSは共有ページの重複を含み、GPU値はサンプル最大である。

ログは`/data/maejima/log/20270101/MyNet_train/`のA=`000110`、B=`000152`、D=`003649`、E=`010141`、F=`012632`。新規開始は実JST日時、resumeは同じRun。`Loss.png`は共同更新Loss、`Validation_BD.png`と`Validation_BD_Objective.png`が性能の主図。CSV/JSONから再生成可能。`scorer_refit`の追加損失はPGへ混ぜず個別保存する。

**正式長期訓練の推奨コマンドは現時点では出せない（NO-GO）。** 構文が実装された開始・再開・評価・推論コマンドは`FINAL_COMMANDS.md`へ分離。開始例は保留中の確認用であり、成功設定の推奨ではない。初期Checkpoint条件の確認、greedy改善、固定対照に対する効果、後半安定性を満たすまで長期へ進めない。全新方式が失敗したため、16/32曲線への無根拠な延長はしなかった。

## 7. 教授97件と修論で記載できる範囲

原文/ページ97/97照合。現状は完全解決2、コード設計実装・追加証拠等14、本文修正65、外部依存9、著者手続3、証拠不足4。`02_issue_plan.csv`のReport46列を参照。共同学習/BD-PG/記録/復元/任意PLYはコード証拠があるが、**学習による安定した圧縮改善、各部分の相乗効果、独立Test、複数seed、完全な祖先履歴、外部ライセンス、論文本体の整合まで解決したわけではない。**

既存68頁版の3.3/3.4/式3.14〜3.17/Algorithm1、表4.2、第4章の出所/全9点/分割/アブレーション、第5章の旧結果を現方式へ合わせる。追加sign/反復/利得重みがある実験は別式・別設定として説明し、元の手法へ混ぜない。SOPAとdownsamplingを区別しAE0でSLNE使用とは書かない。詳細の元箇所はReport44 `THESIS_ACTIONS.md`を継承。

現時点で安全な結論は「既存能力を継承した508102要素の共同微調整系を実装し、実測BDを主目的に40曲線の対照比較を行ったが、新しい4改良方式は開発BD改善に至らなかった」である。既存C8の小改善は別revisionの結果として記載できる。−5%達成、単調な損失低下、収束保証、全97件解決は記載しない。

次に必要なのは、疎で高分散な位置選択信用と、Scorerの採択コスト/入力情報の不足を分離した検証であり、更新数の増加だけではない。今回の予算内では未解決として残す。提出用ソースを保存することと、性能要件を満たした完成モデルであることを区別する。
'''
(R/'Report46.md').write_text(text)
# Update every issue without relabeling plans/negative experiments as resolution.
f=R/'02_issue_plan.csv';issues=list(csv.DictReader(f.open()))
for issue in issues:
 issue['Report46最終検証']='最終45回帰/315更新0一致/360追加count保持/A・F15状態復元。A,D,E,F8曲線ともgreedy両軸悪化、長期NO-GO。'
 issue['Report46性能完了']='未達。学習実効性とBD改善を区別。'
 if issue['指摘番号'] in ['C3','C4','No.1','No.2','No.3','No.4','No.21','No.57']:
  issue['Report46残存課題']+=' 全4改良試験はBD改善未達。安定収束や相乗効果は証明できない。'
with f.open('w',newline='') as stream:w=csv.DictWriter(stream,fieldnames=list(issues[0]));w.writeheader();w.writerows(issues)
print('FINALIZED measured negative results, 45 tests, NO-GO, old assets unchanged')
