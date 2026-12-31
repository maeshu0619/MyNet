"""Report all completed comparison data; never upgrade partial tests to success."""
import json,statistics
from pathlib import Path
OUT=Path(__file__).resolve().parent;BASE=Path('/data/maejima/log/independent_experiments')
def main():
 data=json.loads((OUT/'training_comparison.json').read_text());pairs=json.loads((OUT/'same_epsilon_pairs.json').read_text())
 initial_file=BASE/'report44_development_initial_saved_cpu/evaluation.json'
 initial=json.loads(initial_file.read_text()) if initial_file.exists() else None
 lines=['# Report44：最終共同学習システム・探索比較・提出仕様','',
 'Report43の構造・508,102学習要素・644,062要素の前処理・実測9点BD主目的を維持する。既存コード/Checkpoint/bestは変更しない。CPU診断と同契約の物理cacheだけを用い、新規hybrid・独立Test・正式長期訓練は実施していない。',
 '', '## 1. 事前に定めた比較条件','',
 '- A/B/C：初期epsilon 0.26/0.45/0.60。floor0.08、seed247、宣言済みloot/redandblack/david、予定32曲線。cosineの同じ進行率で減衰し、16曲線完了後（0始まりcycle=16、curve17以降）にfloorを維持する。',
 '- 3曲線は一巡の多様性/安定性だけ。初期の高い探索BDを理由に方式を除外せず、全方式を8曲線へ進める。16/32は8以降の開発greedy・候補学習の証拠に基づく上限付き追加検証とする。',
 '- 3方式共通の条件付き温度とAmount sigmaを使う。元epsilon0.26の時間則を基準に、頻度だけを変える。Whereの実tauは標本Amount/初期境界に条件付きであり、全Whereの数値が同じという意味ではない。',
 '- joint/noneの6条件。直接fullの同じ研究範囲を使い、固定対照が段階移行待ちになる交絡を避ける。noneは同じNetworkだが実学習0、Optimizer state/重み不変を検査。',
 '- AdamW・LR・モジュールclip1・KL・Scorer教師・候補上限2・合法性・N0/N1・Codec・GT/法線・9量子化条件を維持する。No-updateでも候補全計測と同じ探索を行う。',
 '',r'\[J=(B_{D1}+B_{D2})/4+\max(B_{D1},B_{D2})/2.\]',
 '', '変更は本report内のadapterだけ。元full_runの収集/更新を実行時に明示的に組み立て、adapterと元ソースを各Runに保存する。epsilonコインはthetaと独立、条件付き標本log確率/棄却prefix/BD信用は元実装を保持する。古いlog確率のPG Replayなし。Scorer初期値の追加参照626要素は診断用コピーで、推論/Optimizer/学習割合へ入れない。',
 '', '## 2. 初期等価性と実装上の修正','',
 'pilot_equivalence.json：6条件の初期全Tensorは共通初期モデルと一致。各epsilonのjoint/noneの最初の9点はPrune/Plan/bits/stream/復号/D1/D2一致。固定対照は3曲線後も全重み不変、Optimizer state空、更新0。',
 'initial_equivalence36.json：開発4×9点の候補順/Prune/Plan/physical/品質はReport43初期と一致。保存済み同CPU契約の物理値を照合したもので、新規hybridではない。',
 'CPUのnative_curveが通常のpoint collectorより先に走り、既存のguard付き物理再利用が未設置だったため、同じlookupを初期化前にも設置した。学習中のEncoder/head出力をcacheとして再利用しない。追加prefetchは既存/実行中フォルダを上書きせず、入力digest/契約/side/全物理bytes/復号の存在を検査する。cache_warm_receipt.json。',
 '', '## 3. revisionと再開ガード','',
 '6比較Runは共通の保存revision（entry d840859499d8 / protocol 4270ce83224f）で統一。初期cache作成v2と比較revisionを区別する。後から追加した任意Amount幅用の引数を現行コードでresumeしようとすると設定/ソース不一致をガードが拒否した。途中重みや設定を書き換えず、検証したsnapshotをreport44_comparison_codeへ復元し、同じ旧ソースから再開した。失敗ログと0更新の停止も保存している。',
 '現在workspaceの任意sigma-scale入口は別の将来比較用で、比較6Runへ暗黙適用していない。現行5単体試験は温度とsigmaの独立性等を確認するが、幅変更の実点群性能を証明しない。初期manifest相対パスのエラーはActual前に修正し、未完Runも保存した。',
 '', '## 4. 完了曲線と全結果','',
 '|epsilon|更新|完了曲線|新規Actual（初期化含む）|観測探索/点数|有効両軸候補/有効教師候補|平均秒/曲線|',
 '|---:|---|---:|---:|---|---|---:|']
 for e in (26,45,60):
  for kind in ('joint','none'):
   v=data.get(f'{e}_{kind}')
   if not v:continue
   c=v['counts'];lines.append(f"|{e/100:.2f}|{kind}|{v['curves']}|{v['actual_used']}|{c['observer_explored']}/{c['points']}|{c['both_improve']}/{c['candidates']}|{v['mean_transaction_seconds']:.1f}|")
 lines+=['','同じ曲線数・上限400でも新規Actualの実消費は異なる。完全に同じ新規符号化消費量とは主張しない。Raw training Jはtraining_comparison.jsonに悪化も含めて全保存。フレーム難易度差があるため単純なraw下降を学習とは扱わず、同フレーム初期greedyとの差と固定対照の対応差を併記する。この差分図は元の目的関数/Lossを変更するオフセットではない。',
 '', '## 5. 減衰と学習の分離','',
 'same_epsilon_pairs.jsonは同一frame/cycle/seed/epsilon/温度/sigmaでtheta_(t−1)と固定theta0を比較する。最終theta8の評価ではなく、その曲線更新前の学習済み重みの効果。探索率低下による改善はnone側でも起こり得るため区別する。',
 '', '|epsilon|対応曲線数|平均trained−fixed J (pp)|D1差 (pp)|D2差 (pp)|','|---:|---:|---:|---:|---:|']
 for e in (.26,.45,.60):
  v=[p for p in pairs if p['epsilon_initial']==e]
  if v:lines.append(f"|{e:.2f}|{len(v)}|{statistics.mean(p['delta_j'] for p in v):+.6f}|{statistics.mean(p['delta_d1'] for p in v):+.6f}|{statistics.mean(p['delta_d2'] for p in v):+.6f}|")
 lines+=['','この平均は単一seedの対応標本で、独立な長期学習能力の検定ではない。8曲線の訓練露出は3/3/2で全比較共通。',
 '', '## 6. 探索内容・確率・Scorer','',
 '|epsilon|実探索した追加提案|ランダム採択でgreedyから変化|実測候補総数|Scorer RMSE / 初期Scorer同入力RMSE|良い提案の条件付き確率上昇/比較件数|',
 '|---:|---:|---:|---:|---|---|']
 for e in (26,45,60):
  v=data.get(f'{e}_joint')
  if not v:continue
  c=v['counts'];lines.append(f"|{e/100:.2f}|{c['proposal_sampled_eligible']}|{c['selector_changed_greedy_action']}|{c['measured_candidates']}|{v['scorer_rmse']:.6f} / {v['initial_scorer_same_input_rmse']:.6f}|{c['good_probability_increased']}/{c['good_probability_compared']}|")
 lines+=['','操作量はbin/ratio/要求数に加え、side headerから得た実Prune数の初期差を記録した。観測Add/AdjustはPruneとの競合条件になる潜在行動であり、現在も観測Planへ直接渡すのはPruneである。Add/Adjustのbin多様化を直接のAdd/Adjust編集効果とは説明しない。新規候補は同じframe/qの初期候補とのID差であり、新しい編集戦略の獲得を意味しない。異なるフレーム/qの自然な差を探索多様性と取り違えない。候補の生成確率の改善集計は実際の確率的提案枝だけに限定する。greedy枝で保存されたsoftmaxは内部スコアであり実際の標本化確率ではなく、PGにも使わない。確率的枝の条件付き確率は同じ現在state/合法候補で初期Actorと比較し、Scorerの採択確率とは区別する。Scorer初期/現モデルは同一候補入力で比較し、教師は実測9点反実仮想利得。条件付き採択の良い候補massと順位正答も保存した。計画や頻度の変化だけを圧縮改善と判断しない。',
 '', '## 7. 探索なし開発4のBD-rate','',
 '|方式|D1 BD %|D2 BD %|J_BD %|初期両軸非劣化かつJ改善|','|---|---:|---:|---:|---|']
 evals={}
 if initial:
  lines.append(f"|初期|{initial['d1']:.9f}|{initial['d2']:.9f}|{initial['j_bd']:.9f}|基準|")
 for e in (26,45,60):
  for n in (8,16,32):
   f=BASE/f'report44_e{e}_development{n}_cpu/evaluation.json'
   if not f.exists():continue
   v=json.loads(f.read_text());good=bool(initial and v['valid'] and v['d1']<=initial['d1']+1e-8 and v['d2']<=initial['d2']+1e-8 and v['j_bd']<initial['j_bd']-1e-8)
   evals[f'{e}_{n}']=dict(**v,admissible=good);lines.append(f"|epsilon {e/100:.2f}, {n}曲線|{v['d1']:.9f}|{v['d2']:.9f}|{v['j_bd']:.9f}|{good}|")
 lines+=['','未完評価には値を補完しない。各フレーム全9点、Akima/PCHIP/共通品質区間と主/付加bits・元GT PSNRは評価JSON/物理rowに残る。開発4はモデル選択に使うデータで独立Testではない。',
 '', '## 8. 継続と正式採用','',
 '進行中・未確認の項目を成功扱いにせず、正式長期訓練は自動開始しない。初期探索的BDが高いだけで除外せず、8のgreedy開発と有効候補獲得・確率/校正の進捗を見て、有望な方式だけ上限16/32へ進める。単一seedの小改善は長期優位や−5%達成の保証ではない。新規hybrid適格性・複数seed・正式採用の判定は別途明示する。',
 '', '## 9. 教授指摘・再現性','',
 'Report43の97件台帳を継承し、今回の固定対照/同探索率比較/greedy検証が学習効果の証拠になるかを記録する。探索率だけで論文本体・権利・事前学習履歴・独立性の問題を解決したとはしない。比較条件/全結果/保存revisionとコマンドは本README、prospective_protocol.json、各command.json。新しいNetwork・目的・不正な初期性能操作は導入していない。',
 '', '画像はplots/、元の全比較データはtraining_comparison.json / same_epsilon_pairs.json。現時点の完了状況だけを記載し、16/32の結果を先取りしない。']
 width_path=OUT/'width_comparison.json'
 if width_path.exists():
  width=json.loads(width_path.read_text())
  lines+=['','## 10. 温度・Amount幅の独立診断','',
   'PruneのAmount binが主に5に集中したため、頻度8曲線比較の完了後に独立した重み固定3曲線診断を追加した。epsilon0.45・floor0.08・seed/3フレーム/horizon32を共通とし、温度1.35のみ、または観測連続Amountのsigma倍率1.5のみを変更する。温度はCategorical/提案/Whereに共通するbase値であり、Gumbelだけの操作ではない。幅診断のActual上限は各200、基準は400だが、3曲線分の実消費を明記し、上限による打切りがないか確認する。',
   '', '|重み固定条件|曲線|観測探索|Prune bin頻度|学習3曲線内Actual|現在Anchorに対する両軸改善候補/教師候補|',
   '|---|---:|---:|---|---:|---|']
  for label,v in width['values'].items():
   c=v['counts'];lines.append(f"|{label}|{v['curves']}|{c['observer_explored']}|{v['sampled_amount_bins'].get('Prune',{})}|{v['training_actual']}|{c['both_improve']}/{c['candidates']}|")
  lines+=['','初期Tensor一致、全重み/Optimizer不変をwidth_comparison.jsonで検査する。3曲線は多様性・初期安定性だけで、幅設定の学習能力・長期優位・正式採用を証明しない。悪化したBDもJSON内に全保存し、選別しない。']
 decision_path=OUT/'extension16_decision.json'
 if decision_path.exists():
  d=json.loads(decision_path.read_text());lines+=['','## 11. 上限16曲線の継続判定','',
   f"epsilon0.26の8曲線greedy開発4平均が両軸非劣化かつJ改善を満たしたため、同じ保存revision/horizon32/探索law/seed/3訓練フレームのjointとnoneを16曲線へ延長する（各Actual上限800）。根拠はextension16_decision.json。8曲線の等予算比較はcomparison8.json/pairs8.jsonとして保存し、16曲線の結果と混在させない。初期性能や重みの強制置換は行わない。",
   '', '0.45は8曲線でD2/Jが改善してもD1平均が初期より悪化したため、追加計算を0.26へ優先配分した。これは初期探索BDの悪化を理由とした除外でも、長期能力の否定でもない。0.60は独立にgreedy開発4で確認する。16→32はextension32_gate.jsonに事前記録した両軸/目的値/複数フレーム/整合性の条件を満たした場合だけ検討する。正式長期訓練を自動開始するものではない。']
 final_path=OUT/'final_findings.md'
 if final_path.exists():lines+=['',final_path.read_text()]
 lead=OUT/'submission_summary.md'
 if lead.exists():lines[2:2]=[lead.read_text(),'']
 (OUT/'Report44.md').write_text('\n'.join(lines)+'\n');(OUT/'development_comparison.json').write_text(json.dumps(dict(initial=initial,learned=evals),indent=2))
 print('Report updated; greedy evaluations completed',len(evals))
if __name__=='__main__':main()
