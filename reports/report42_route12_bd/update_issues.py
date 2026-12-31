"""Reuse all 97 original items; append evidence, never rewrite the professor's text/status."""
from pathlib import Path
import csv,json,collections
p=Path(__file__).parent/'02_issue_plan.csv'
rows=list(csv.DictReader(p.open()));fields=list(rows[0])
for r in rows:
 issue=r['指摘番号'];problem=r['共通問題ID']
 code='既存原文・分類を継承。今回は論文本体・書誌・著者手続を編集していない。'
 evidence='一次・二次調査の個別locator/原文を参照。今回の実装だけでは完了としない。'
 remaining=r['解決確認条件']
 if problem=='P02':
  code='bd_run/bd_point：同一方策9点の実測BD-PG、基本6群/追加Actor学習、Scorer反実仮想BD教師。bd_features：Where578/Adapter2344/fusion57920のPrune条件付き接続。'
  evidence='hybrid18_final_summary.json（更新0一致）、comparison_summary.json（A/B/C各8）、real_resume_equality.json、continuous2_fusionの主BD勾配/実更新。'
  remaining+='。論文をReport42の実際のBD-PG/条件付きPrune/補助係数・段階/Optimizerへ合わせる。全78440が毎回有効更新、または−5%達成とは説明しない。'
 elif problem=='P04':
  code='全9点のbits/bpp/PSNR/stream・Plan hash、Akima/PCHIP、曲線とValidationの別CSV/PNG、時間・Actualを新規Runへ保存。'
  evidence='comparison_summary.json/performance_and_weights.json、各Runのcurve_*.json/curves.csv/validation.csv。'
  remaining+='。正式採用後の全系列・複数seed・構成要素アブレーション、同一cache条件の詳細時間比較が未完。'
 elif problem=='P03':
  code='学習IDと開発Validation IDを分離して検査。Testを学習/段階/選定へ投入しない。strict曲線の無効点を削除せず停止/別制約コストを明示。'
  evidence='bd_run.mainのsplit検査とsource manifest、Report35/35-1の祖先学習履歴・ricardo診断を継承。'
  remaining+='。42.pthを含む全祖先の学習履歴は完全復元できず、未学習系列/独立Testの保証は未証明。'
 elif problem=='P09':
  code='BD_FORMAL_README：v2の開始/再開/評価/描画入口を整理。ソースsnapshot・checkpoint hashとstrict再開guard。'
  evidence='final_tests.log、real_resume_equality.json、保存ソース評価のeval_adapter_*証跡。'
  remaining+='。絶対パス、外部環境/第三者重みの取得・権利・LICENSE・公開cache整理は未実施。'
 elif problem=='P01':
  code='新Runはsources.json/source_snapshot/provenance.jsonとinitial/latest/bestを保存。旧図表の出所を書き換えない。'
  evidence='各report42_* Run。旧68/78頁版・旧図4.4の同定はReport35-1の未解決事項を維持。'
 if issue=='No.80':
  code+=' mode inferはjoint_ply.inferへ接続。未登録名の実PLYで候補Forward→Plan→編集PLY→圧縮・復号の独立試験を実施対象とした。'
  evidence+=' infer_v4.log/独立出力。登録情報の初期ロード依存は残り、別名にした既知点群を未知形状汎化の証明にしない。'
 r['Report42実装']=code;r['Report42検証・未完']=evidence+' 残存：'+remaining
 r['Report42完了判定']='コードの限定検証と論文/実験/権利の完了を分離。個別状態は原本照合時の分類を維持し、計画を解決済みにしない。'
with p.open('w',newline='') as f:
 w=csv.DictWriter(f,fields);w.writeheader();w.writerows(rows)
assert len(rows)==97 and len({r['指摘番号'] for r in rows})==97
counts=collections.Counter(r['状態'] for r in rows)
(p.parent/'issue_counts.json').write_text(json.dumps(dict(total=len(rows),inherited_original_status=counts,scope='No thesis/author/license item was automatically resolved by Network implementation'),ensure_ascii=False,indent=2))
print(dict(counts))
