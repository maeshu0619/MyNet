"""Preserve the 97 original texts and their old states; add scoped Report43 evidence."""
import csv,json,collections
from pathlib import Path
root=Path(__file__).resolve().parent;rows=list(csv.DictReader((root.parent/'report42_route12_bd/02_issue_plan.csv').open()))
method={'C3','C4','No.1','No.2','No.3','No.4'}
unknown={'C1','C2','C5','No.20'}
manual={'C15','C16','C17'}
for r in rows:
 i=r['指摘番号'];problem=r['共通問題ID'];status=3
 evidence='phase2/02_issue_matrix.csvと03_thesis_corrections.mdの原文・現68頁locatorを再利用。今回PDFの本文は編集していない。'
 code='変更なし。最新の論文と原文に対する個別の訂正指示を継承。'
 remaining=r['解決確認条件']
 if i in method:
  status=2;code='full_observer.FullObserver: 元42のEncoder/Adapter/Amount/Add-Prune-Adjust順位を実確率へ接続。full_run.collect/main: 基本6群・追加Actorと実測9点BD-PG、ScorerはBD反実仮想Huber/順位。full_credit: 量子化条件別の行動独立baseline。'
  evidence='tests_verified.logの69件、training_summary.jsonの実測BD-PG単独/clip/実更新、feature_learning.jsonのgreedy特徴・Prune変化、resume_equality.jsonの25一致。V4短期8曲線と開発比較はdevelopment_comparison.json。CPUと新規hybridを区別し、未達性能を成功扱いにしない。'
  remaining+='。全体共同学習の実更新と探索なし開発両軸改善、正式hybrid検証、論文PDF40–52の学習式/Algorithm1を一致させる。'
 if problem=='P04':
  code='full_runの全9点physical bits/bpp/元GT PSNR、Plan/stream/復号hash、Akima/PCHIP、curve CSV、full_monitorの実Training Step PNG。';status=2 if i in {'No.11','No.12','No.13','No.14','No.16','No.18','No.22'} else 3
  evidence='V4の8曲線×2方式・各全9点、初期/学習後の開発4×9点は各Run/evaluation*.json、development_comparison.json。CPUの計測時間はtraining_summary.json、外部Codec復号はdecode_novel.json。新規hybrid/正式全系列/汎化/同実消費予算の比較は未完。'
 if i in unknown:
  status=6
  remaining+='。旧78頁版/図原本または42・Rootを含む完全な祖先学習履歴は今回も新証拠なし。既知分はReport36/Report40のhash付き資料を維持。'
 if i in manual:status=5;remaining+='。著者・大学の正式手続が必要。コードでは代行・完了認定しない。'
 if problem=='P09':
  status=4;code='FULL_BD_READMEと新Runのsource_snapshot/provenance/初期・最新・best、旧Report42の厳密source guard復元用export_revision.py。既存ファイル削除・権利推測はしていない。'
  evidence='saved_report42_guard.json:1057項目のsource一致。既存の研究室パス/署名付き外部資産への依存は残る。'
 if i=='No.80':
  status=2;code='full_run --mode inferから既存joint_ply.inferへ接続。現在モデルの観測Forwardと新規Planを用いる。GT法線/PSNR教師は推論不要。'
  evidence='novel_ply.log/decode_novel.json: 新規合成12728点で2928bitsと原Codec Decoderの整数集合一致。real_ply.log: 未登録名の既知形状で833削除・15288bits。CPU試験であり正式hybrid/未知の実形状への汎化は未証明。'
  remaining+='。新規hybridと未知の実形状の試験が必要。既知点群の別名を未知形状汎化とは説明しない。'
 if i in {'No.69','No.70'}:
  status=1;evidence='phase2/03_thesis_corrections.md: 現68頁PDF54では旧報告の文字化け・AdamW重複文が存在しない。No.4の最適化設定不一致は別項として未完。';remaining='旧誤字に対する追加置換は不要。採用設計の訓練設定はNo.4で統一。'
 r.update({'Report43変更前':r['Report42完了判定'],'Report43変更後':code,'Report43対応状況':str(status),'Report43根拠':evidence,
  'Report43残存課題':remaining,'Report43論文反映':r.get('Report38論文修正',r['対応方針']),
  'Report43論文作業必要':str(status not in {1,4}),'Report43追加実験必要':str(status==2),'Report43原文再照合':'18頁抽出全文と全97原文列を照合、原本hash一致'})
assert len(rows)==97 and len({r['指摘番号'] for r in rows})==97
with (root/'02_issue_plan.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,list(rows[0]));w.writeheader();w.writerows(rows)
counts=collections.Counter(int(r['Report43対応状況']) for r in rows)
(root/'issue_counts.json').write_text(json.dumps(dict(total=97,status_counts=counts,labels={1:'完全解決',2:'コード・設計上の対応と追加実験',3:'論文本体修正',4:'外部依存・権利・第三者再現性',5:'未解決・著者手続',6:'証拠不足'}),ensure_ascii=False,indent=2))
print(counts)
