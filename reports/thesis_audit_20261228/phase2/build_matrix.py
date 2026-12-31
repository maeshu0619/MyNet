from pathlib import Path
import re,csv,json,collections
p=Path(__file__).parent;pages=(p/'review.txt').read_text().split('\f');items={};current=None
for pg,text in enumerate(pages,1):
 if not 10<=pg<=16:continue
 for line in text.splitlines():
  if re.match(r'^\s*\d+\s*/\s*18\s*$',line):continue
  m=re.match(r'^\s*(C\d+|\d{1,2})\s+(.*)',line)
  if m:
   key=m.group(1);key=key if key.startswith('C') else 'No.'+key
   if key in items:raise RuntimeError('Duplicate '+key)
   current=key;items[key]={'教授PDFページ':pg,'原文':m.group(2).strip()};continue
  if line.strip().startswith(('No.','修正する事項','著者に確認','推奨する修正','確認範囲')):current=None;continue
  if current and line.strip():items[current]['原文']+=' '+line.strip()
expected=[f'C{i}' for i in range(1,18)]+[f'No.{i}' for i in range(1,81)]
assert set(items)==set(expected),(set(expected)-set(items),set(items)-set(expected))
(p/'review_items_raw.json').write_text(json.dumps(items,ensure_ascii=False,indent=2))
summaries='''共同学習という説明を実装へ合わせる
損失関数と係数を実装へ合わせる
RDコストのD1/D2統合を実装へ合わせる
Optimizer数・Weight Decay・clipを実装へ合わせる
第3章と表4.4の版を統一
図4.4の縦軸損失の説明を修正
独立評価という表現を実態へ合わせる
追加編集が幅1.75未満で無効であることを明記
Actorの手動priorを式へ追加
表4.2のTBD四箇所を埋める
量子化条件別bits/PSNR表を追加
RD曲線を追加
Merge/Restore/Keepと占有構造の統計を追加
MINEの五空欄と訓練/校正区別を補完
Search-RDO比較と時間の記述を実験対象へ合わせる
PCHIP結果を掲載または未実施の主張を削除
表4.4の説明をMINEを含むものへ修正
無編集/基本のみ/追加込みのアブレーション追加
訓練/校正/検証フレーム表を追加
基本モデルの訓練履歴を記載
基本Networkの入力・層・Root方策を記述
前処理時間の実測を追加
ricardo除外と理由を明記
Checkpoint選定規則とStepを明記
VVNと異条件での優越主張を撤回または同条件評価
結論の評価範囲が三フレームであることを明記
一seedの制約を記載または複数seed評価
VVN surrogateの対象をG-PCCへ修正
VVN著者への帰属とSOPA説明を確認
VVNが本論文中の略称であることを明記
8iVFBの名称と引用を修正
AE0でSLNEを使わない説明へ整合
VVNと提案の共通操作を認め本質的差異を説明
参考文献1を8iVFBへ差替
参考文献8の巻・ページを補完
参考文献9を掲載版へ差替
参考文献15/24/25を統合
参考文献26をCD原典へ差替
参考文献27をpoint-to-plane原典へ差替
参考文献32をWilliams1992へ差替
参考文献34をBurges2005へ差替
D1/D2とBD-rateの原典を引用
参考文献の出版種別を修正
雑誌名・会議名を補完
固有名詞の大文字を保護
引用表記を統一
CD/Fit/修復の残存説明の位置付けを修正
Policy/自己探索/Actor/Scorerの用語統一
第2章導入の定型文・研究対象・本稿を修正
式2.8/2.28のlambdaの掛かる項を統一
解像度添字の向きを統一
X0の定義を統一
SOPA正式名称を統一
表2.3を既存手法の結果と明記
採点/評価Networkの用語を統一
関数・圧縮損失・符号量の記号を整理
報酬とコストの符号を説明
SparsePCGCの空白表記を統一
bitとbppを統一
BD-rateの重複文章を削除
規則的ためを不規則なためへ修正
点群定義の式を追加
処理としを処理としてへ修正
幾何精度の再現精度を修正
詳細情報がの量・図参照を修正
大きい値ののビットを修正
図に示すへ図番号を追加
Voxel占有説明・数字・乗算表記を修正
MPEGの文字化けを修正
AdamWのはは重複を修正
図2.12/2.13のキャプションを分離
READMEの版・訓練・最良モデルを統一
READMEへ実行環境追加
絶対パスを設定可能にする
外部依存の取得・配置手順を追加
最良重みと評価CSVの所在を明記
README/LICENSE/依存一覧を整備
公開キャッシュと空ファイルの整理
第三者コード・重みの出典と権利を整理
任意PLY入口または登録制限の明記'''.splitlines()
assert len(summaries)==80,len(summaries)
cs=['表4.4の版・Checkpoint','図4.4のRun・損失','共同学習損失の実装有無','基本Networkの実更新','基本重みの学習データ','追加編集の初期重み','評価フレームの独立性','ricardoの除外','VVN掲載版の著者説明','学習率・Episode・Step','正式なREADME手順','八系列結果の掲載と分割','文献書誌の確認','VVNのsubtree編集との区分','表紙・概要の別ファイル','生成AIの申告','正式な類似度検査']
problems={
 'P01':('版と結果の混在','PDF40–52/59–64','P0','E','論文とコードの両方を修正','現版第3章はRoute10型、第4章は明記されたRoute8、結論は別のAmount共有型。現表4.4はRoute8の78更新。旧78ページPDFと元図4.4は未提供。','03_thesis_corrections.md §版と出所','採用版・重み・raw CSV・図・数式の一対一manifestを作成。記述整備と記録が先。','新規評価の要否を原CSV確認後に決定'),
 'P02':('実際の学習対象と目的','PDF40/46–52/54–55','P0','D','論文のみ修正','一次調査のhalf:追加144のみ、期待RD+KL、AdamW一つ。現稿はPG/Adam/clip5/温度2/entropy1e-4等で不一致。','../report.md §3–4; counterfactual.py:110–185; shared_run.py:571–598','共同学習を必須と解釈せず、採用法の実態へ式・図・設定を合わせる。','追加訓練は自動的には必要なし。改善証明には評価必要'),
 'P03':('学習履歴と評価独立性','PDF53/58–62','P0','E','追加評価が必要','ValidationとTestの用語は現版で分離されたが、継承42.pth等の全学習フレーム履歴は未証明。フレームと系列独立は別。','../report.md §6/9; route9_allseries/baseline.py:24–43','使用目的付き分割台帳を作り、履歴不明なら独立性不明を明記。','同一条件の留保フレーム評価、複数seedは範囲明記で代替可'),
 'P04':('不足実験とデータ出所','PDF54–62','P0','E','追加評価が必要','旧空欄・TBDは現版にないが、現在halfの全9点結果・RD図・編集統計・時間・同条件アブレーションは現章に掲載されていない。','runtime_validation.csv; ../report.md §6; 05_experiment_plan.md','Route8結果のラベルを保ち、現在方式の結果を別表で実データから作る。','既存CSV/ログ再整理を先行'),
 'P05':('VVNとCodecの記述','PDF34–39/48/54/56','P1','D','論文のみ修正','VVNはG-PCC surrogate。著者らのSOPA/SLNE説明は既存原PDFに存在する。チェックは条件付きの出典確認であり不存在の断定ではない。','../vvn_local.txt:424–474; native_compact.py:14/36; 03_thesis_corrections.md','共通操作を認め、AE0の実行範囲と一般Codec説明を分ける。','優越比較を行うなら同条件再評価が必要'),
 'P06':('記号・階層・点数','PDF40/42–50/54','P1','D','論文のみ修正','X0が量子化前処理とAnchorの両方を指す。後段のN0/N1保存はAnchor基準。現在式3.14は百分率、halfのcomは対数。','../report.md §7; adaptive_actor.py:18–36; cached_metric.py:44–54','Original/量子化X/Anchor A/最終Y/復号を添字で区別し式を実装へ統一。','理論整合のための再訓練は不要'),
 'P07':('参考文献','PDF66–68、本文引用箇所','P1','G','論文のみ修正','原報告の書誌提案は確認した。現版にも旧文献番号が残る。DOI・出版版・CD原典等の採用は著者確認/一次書誌照合が必要。','review PDF13–14; thesis PDF66–68','原典と掲載版の書誌へ統一し、引用番号をLaTeX側で一括更新する計画。','コード/BDへの影響なし'),
 'P08':('表記・図の体裁','個別の現版検索ページを参照','P2','D','論文のみ修正','旧文言が現版に残るかを検索。未検出を図内文字まで解消済みとは扱わない。','review PDF14–16; thesis_pages.txt','現版に存在する文言だけ直し、旧番号を機械的に適用しない。','コード/BDへの影響なし'),
 'P09':('公開・再現・任意PLY','README/推論入口、PDF53/56','P1','F','公開環境の整備','一次Git調査を再利用。現在のCLIは登録split/seriesを要求。推論入口もnative_curveや品質評価を計算する経路が残る。','shared_run.py:names_for/result_row; planning_input.py:Corpus.state_from; ../local_diff.txt','登録データadapterと純推論を分離、既定パス互換、重み/結果manifest、権利確認。','新しい入口に回帰評価が必要。重み再訓練は原則不要'),
 'P10':('著者の判断・手続','表紙/概要/AI/検査','P0','G','著者本人による対応','表紙・概要の別ファイル、生成AI利用の申告、大学の正式類似度検査はコードから証明できない。','review PDF11 C15–17; 07_unresolved.md','著者と所属機関で確認。PDFの作成ソフトだけからAI利用を断定しない。','実験不要')}
mapn={}
for n in [1,2,3,4,8,9,20,21,47,48,55,57]:mapn[n]='P02'
for n in [5,6,24]:mapn[n]='P01'
for n in [7,19,23,27]:mapn[n]='P03'
for n in [10,11,12,13,14,15,16,17,18,22,26]:mapn[n]='P04'
for n in [25,28,29,30,31,32,33,53,54]:mapn[n]='P05'
for n in [50,51,52,56,59]:mapn[n]='P06'
for n in range(34,47):mapn[n]='P07'
for n in [49,58,60]+list(range(61,72)):mapn[n]='P08'
for n in range(72,81):mapn[n]='P09'
assert set(mapn)==set(range(1,81))
mapc=['P01','P01','P02','P02','P03','P02','P03','P03','P05','P02','P01','P03','P07','P05','P10','P10','P10']
thesis=(p/'thesis.txt').read_text().split('\f');rows=[]
for key in expected:
 is_c=key.startswith('C');n=int(key[1:] if is_c else key[3:]);pid=mapc[n-1] if is_c else mapn[n];title,where,priority,status,work,fact,evidence,action,exper=problems[pid]
 summary=cs[n-1] if is_c else summaries[n-1]
 raw=items[key]['原文'];matches=[]
 for term in re.findall('「([^」]+)」',raw):
  short=re.sub(r'\s+','',term)
  if 2<len(short)<50:
   matches += [i for i,s in enumerate(thesis,1) if short in re.sub(r'\s+','',s)]
 if not is_c and n in [10,17,28,69,70]:
  fact+=' 現版では旧対象の表/図番号・文言が消失または置換。旧修正指示をそのまま適用しない。'
  status='D';work='修正不要' if n in [17,69,70] else '論文のみ修正'
 if key in ['C1','C2']:
  status='H';fact+=' 旧78ページ版そのものと元図ファイルがないため、歴史的な表/図の確定は不可。現68ページ版の対応は別途特定。'
 if key=='C9':status='G';fact+=' TIP掲載版とローカル原PDFの版同一性は未確定。'
 rows.append({'指摘番号':key,'教授PDFページ':items[key]['教授PDFページ'],'指摘の正確な要約':summary,'教授原文抽出':raw,'旧対象章節等':re.split(r'\s{2,}',raw,maxsplit=1)[0],'現論文PDFページ':','.join(map(str,sorted(set(matches)))) or where,'教授が問題視する理由':title+'の根拠・説明の不整合または不足','共通問題ID':pid,'一次関連証拠':evidence,'最新実態と差分':fact,'状態':status,'副状態':'E' if pid in ['P01','P02','P03','P04'] and status!='E' else '', '必要作業':work,'対応方針':action,'対象ファイル章節':where+' / '+evidence,'追加実験':exper,'既存性能への影響':'論文・再現入口の整備では重みを維持。学習対象の変更は別試験で非劣化確認まで不採用。','解決確認条件':'原文と現版の差を明記し、'+action+' 原数値・コード・重みの対応を著者が確認。','優先度':priority,'原文照合済み':'yes','現版の版一致':'no: review78pages vs supplied68pages'})
with (p/'02_issue_matrix.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
counts=dict(primary_status=dict(collections.Counter(r['状態'] for r in rows)),work=dict(collections.Counter(r['必要作業'] for r in rows)),total=len(rows),all_raw_review_items_present=set(items)==set(expected))
(p/'matrix_counts.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2));(p/'problem_groups.json').write_text(json.dumps(problems,ensure_ascii=False,indent=2));print(counts)
