from pathlib import Path
import json,csv,hashlib,ast
O=Path(__file__).parent;A=O.parent;P=A/'phase2'
def write(name,text):(O/name).write_text(text.strip()+'\n')
# Reuse all individually checked original issues; retain their complete phase2 fields.
with (P/'02_issue_matrix.csv').open() as f:rows=list(csv.DictReader(f));oldfields=list(rows[0])
print('matrix columns',oldfields)
newfields=['phase3_design_effect','phase3_action','phase3_target','phase3_evidence_needed','phase3_acceptance','phase3_priority','phase3_residual_risk','phase3_completion']
updates={
'P01':('設計を変えても版混在は解決しない','68頁版を採用設計へ統一。旧78頁/旧図表は別履歴として出所確認','論文3–5章; manuscript_map.csv','採用manifest・元CSV・図とCheckpointの対応','全式図表が同一方式と結果へ対応','P0'),
'P02':('共同更新が実証できた範囲だけ主張可能','段階的共同微調整案を16/32/64更新の対照で判定','shared_training.py; first_planner.py; inherited_policy.py; 論文3.4','基本/後段それぞれの実勾配・更新・行動・RD対照','共同更新と同条件学習効果を分けて証明','P0'),
'P03':('新方式の式と実装の再照合が必要','J最終目的、PG、Scorer補助、KLを区別し係数を事前固定','shared_training.py; counterfactual.py; 論文3.4','behavior確率一致・有限差分・実測教師の対応','未使用損失を掲載しない','P0'),
'P04':('Networkの学習対象拡張だけでは評価不足は解消しない','同一初期/学習後/凍結対照/基本のみを比較','評価manifest; 論文4章','全9点bits/PSNR/Akima/PCHIP・操作統計','固定開発4指標の非劣化と系列別結果','P0'),
'P05':('継承する限り祖先データ利用の影響は残る','ancestral_protocol_framesとbankをもとに祖先利用歴を開示','lineage_bank_details.json; 論文4.1','全継承モデルの訓練/校正/選択履歴','独立性不明を独立Testと呼ばない','P0'),
'P06':('方式変更でVVNとの公平性は自動解決しない','原文・設定・weights・フレームの比較条件を明示','phase2/05_experiment_plan.md; 論文2/4章','双方のCodecSHAと測定契約','参考値と統一比較を区別','P1'),
'P07':('共同学習の有無とCodec説明は別','AE0/SR2とSOPA/SLNE/Native/Actualを正しく記述','論文2–4章; cached_metric.py','主+side・法線・Original GT・設定receipt','不使用SLNEを導入せず記述訂正','P0'),
'P08':('設計採用後も再現入口は別整備が必要','任意PLYadapter・パス設定・manifest・環境・配布範囲を整備','shared_run.py; planning_input.py; README','クリーン入口・任意PLY・Decoder互換・公開許諾','既存モデルを変更せず再現可能な入口','P1'),
'P09':('Network変更では解消しない','原文の用語・図表・書誌・数式記号を個別訂正','02_issue_plan.csvの原文と論文locator','一次出典・修正原稿の目視照合','該当誤記が原稿から除去される','P1'),
'P10':('Network変更では解消しない','著者本人が所属機関規定・生成AI利用・類似度検査を確認','論文・著者手続','実施記録と正確な利用開示','著者/大学の手続完了','P0')}
# Preserve phase2 problem identifiers exactly.
updates['P03']=updates['P05']
updates['P05']=('設計変更ではVVN/Codecの説明問題は解消しない','共通操作とG-PCC surrogate、AE0のSLNE不使用、SOPA/Native/Actualを分離して説明','論文2–4章; phase2/05_experiment_plan.md','VVN原文・CodecSHA・Original GT・主side測定契約','不正確な研究差異と不使用機能の主張を除く','P1')
updates['P06']=('記号問題は共同学習と独立','X/A/Y/復号とN0/N1、対数率と百分率を統一','論文3章; manuscript_map.csv','式・コードの定義照合','同一記号を異なる集合に使わない','P1')
updates['P07']=('設計変更では書誌は解決しない','教授の各原文に従い一次書誌と引用番号を整合','参考文献; phase2/02_issue_matrix.csv','出版社/原典の書誌・著者確認','引用と書誌と主張が対応','P1')
updates['P09']=updates['P08']
updates['P08']=('設計変更では誤字・図体裁は解決しない','現原稿に残る各誤記と重複captionを個別訂正','phase2/03_thesis_corrections.md; 原文個別locator','改稿の目視照合','全対象の修正文確認','P1')
# Look up actual group identifiers and fall back explicitly rather than marking solved.
for r in rows:
 group=next((r[k] for k in oldfields if 'problem' in k.lower() or '共通' in k), '')
 gid=next((g for g in updates if g in group),'')
 if not gid:
  alltext=' '.join(str(v) for v in r.values());gid=next((g for g in updates if g in alltext),'P09')
 effect,action,target,evidence,accept,priority=updates[gid]
 r.update(dict(zip(newfields,[effect,action,target,evidence,accept,priority,'未実装・未正式評価。phase2の個別原文/未解決事項を引き継ぐ','計画のみ・未解決（既に修正不要と確認した項目はphase2判定維持）'])))
with (O/'02_issue_plan.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=oldfields+newfields);w.writeheader();w.writerows(rows)
assert len(rows)==97
# All original module counts are reused, not recounted.
probe=json.loads((O/'gradient_probe.json').read_text())['results']
with (O/'gradient_coverage.csv').open('w') as f:
 fields=['module','total','half_registered','half_optimizer','probe_registered','probe_optimizer','probe_grad_present','probe_grad_nonzero','probe_changed','real_inference_causal_count','scope']
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for n,count in [('first.root',9505),('first.prune',650),('first.fine',1474),('first.top',1322),('first.local_actor',2717),('first.selector',1202),('second.actor',774),('second.scorer',626)]:
  d=probe.get(n);w.writerow(dict(module=n,total=count,half_registered=144 if n=='second.actor' else 0,half_optimizer=144 if n=='second.actor' else 0,probe_registered=d['registered'] if d else '',probe_optimizer=d['optimizer'] if d else '',probe_grad_present=max(v['grad_present_elements'] for v in d['steps']) if d else '',probe_grad_nonzero=max(v['grad_nonzero_elements'] for v in d['steps']) if d else '',probe_changed=d['changed_elements'] if d else '',real_inference_causal_count='',scope='合成特徴のCPUグラフ試験。Actual/実点群での有効学習数ではない' if d else '今回未測定。過去Actual勾配はReport32診断参照'))
# Fresh limited code index.
paths=['models/route9/policy.py','models/route6/model.py','experiments/route9_online/foundation.py','experiments/route9_refine/policy.py','experiments/route9_joint/value.py','experiments/route9_joint/run.py','experiments/route9_precision/learner.py','experiments/route9_toprefine/model.py','experiments/route9_selector/train.py','experiments/route9_selector/collect.py','experiments/route9_stability/learning.py','experiments/route11/inherited_policy.py','experiments/route11/inherited_training.py','experiments/route12/shared_training.py','experiments/route12/shared_run.py','experiments/route12/shared_policy.py','experiments/route12/counterfactual.py','experiments/route12/first_planner.py']
index={}
for p in paths:
 tree=ast.parse(Path(p).read_text());index[p]={n.name:n.lineno for n in ast.walk(tree) if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
write('code_index.json',json.dumps(index,ensure_ascii=False,indent=2))
# Manuscript locators reused from phase2, not a PDF re-extraction.
write('manuscript_map.csv','''範囲,現原稿,提案方式での扱い,最小変更,必要証拠
第3章全体/図3.1～3.10,幾何と移送等の図を含む,実装に合う編集説明は維持,内部条件付き二段と最終一回適用を区別し学習矢印のみ更新,図ごとの実装照合
PDF40～49/ActorとScorer,19次元Actorと23次元Scorer,継承coreの説明は維持,144残差を保持する場合その構造と固定priorを追記,学習管理manifest
PDF40及び49/X0,未編集とAnchorで意味が変わる,記号統一が必要,P=原点群 X=量子化 A=基本 Y=最終 復号を別記,数式全検索
PDF49～52/3.4及び式3.1～3.17の関連部分,Route8の逐次PGとclip5等,旧方式のまま維持不可,最終RD PGと二Optimizerと補助損失と参照KLへ置換,採用コードの係数と勾配試験
PDF54/SLNE,AE0でB_SLNE=0,この説明を維持,SOPAをdownsampleと呼ぶ箇所のみ訂正,Codec契約
PDF59～62/4章,Route8の78更新と表4.4選定,Route12結果として転用不可,Route12同条件表と曲線へ差替え 旧Route8は参考比較へ移動,新しい正式評価CSVとhash
現図4.4,存在しない,旧図番号を再利用しない,必要図を新規採番 元画像出所を記録,旧78頁原本は別途
PDF63～64/結論,20Episode2000Stepの別方式,置換必須,採用方式の実測結果と限界のみ述べる,最終manifest
参考文献及び誤字,phase2原文対応表,設計と独立に修正可,phase2のNo28～71等を個別に対応,原典と改稿確認
''')
