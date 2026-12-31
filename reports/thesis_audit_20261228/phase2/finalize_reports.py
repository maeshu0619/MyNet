from pathlib import Path
import csv,json,hashlib,collections,re,shutil
p=Path(__file__).parent;primary=p.parent
with (p/'02_issue_matrix.csv').open() as f:rows=list(csv.DictReader(f))
notes={
'C9':'訂正：再利用したVVN PDFは冒頭にTIP VOL.35,2026,1052、DOI一致があり掲載体裁資料と同定できた。該当著者説明を確認。報告書は不存在を断定せず確認を要求している。',
'C8':'原数値確認済み。ricardo frame0108の無編集基準で幅2.5=4560bits/D1 54.9505/D2 56.1580、幅3=4576bits/D1 53.4639/D2 54.3849。主列497→499byte、side73byte固定。最新hybridの全9点は未測定。',
'No.1':'現稿PDF54は基本モデル固定と既に記載。共同学習へ戻す必要はない。現稿の「Policy学習」をhalfの追加144だけへ明確化する。旧要求のActor/Scorer両方学習も現在halfには当てはまらない。',
'No.2':'現稿は式3.14–3.17、旧3.27–3.43は存在しない。3.17のPG+Entropyをhalfの有限条件付き期待RD+KLへ置換する案。',
'No.3':'現稿式3.15はworstのみだが最新halfはmean/max混合。旧コードへ合わせてworstへ戻す原指示を最新コードへ適用しない。',
'No.4':'現稿PDF51/55はAdam、LR1e-4、clip5。halfはAdamW一つ、LR0.01（残差のみ）、WD0、clip1。',
'No.5':'現稿では旧表4.4の3系列BD値は消失。第3章は6出力Actor、第4章はRoute8 78更新、5章は別の条件付き/Amount共有実験で不一致が残る。',
'No.6':'現68ページ版に図4.4はない。旧図の出所は78ページ版または元PNGが必要。現稿にhalfの損失曲線を載せるなら実目的名と単位を新規明記。',
'No.8':'shared_policy.py:10のq<1.75で後段0候補は残る。幅1/1.25/1.5の基本編集まで無効と書かない。',
'No.9':'現稿式3.6のsoftmaxには固定priorと144残差がない。frozen logit+残差+priorを明記。',
'No.10':'現稿表4.2は環境表、TBDは消失。学習条件は表4.3だが内容がRoute8でhalfと不一致。',
'No.13':'現稿4.5.3はFineAdd66/70等のRoute8統計。halfのMerge/Restore/Keep統計を裏付ける表ではない。',
'No.16':'現稿4.3.3でPCHIPを実施すると記すが表4.8はAkima。halfの同じ9点/フレームでPCHIP列を提示する。',
'No.17':'旧表4.4の説明自体は現版に存在しない。現表4.4はモデル選定指標でありVVN/MINEのBD表ではない。',
'No.23':'原根拠をricardo_baseline_evidence.jsonへ保存。全点保持しstrict無効と診断積分を区別。現稿の対象をhalfにする場合は名前と値を明記。',
'No.24':'現表4.4の30/54/78行はRoute8 selection_historyのcheckpoint/criterionと対応。最新halfではdiagnostic best_axesと正式4軸bestを区別。',
'No.25':'VVN同一3フレームはサーバに存在。比較Codec重みhash・設定一致・VVN実装/重み・全祖先学習履歴は未確認。異条件参考比較へ限定可能。',
'No.26':'現稿5章は旧3フレーム優越の結論ではないが、別実験の2000Step/20Episode/Amount共有値が混在し、現在halfの結論ではない。',
'No.28':'現版に旧図3.18はなく、VVN surrogateをSparsePCGC模倣とする旧説明はテキスト未検出。G-PCC模倣とする既存VVN原文を基準に維持。',
'No.29':'VVN掲載体裁PDFに著者のSOPA/SLNE説明を確認。作者見解を自分AE0実装の機構説明と混同しない。原指摘は条件付きの出典確認であり不存在断言ではない。',
'No.32':'現稿PDF54ではAE0なのでB_SLNE=0と明記済み。PDF38の一般Codec説明を実験でSLNE使用した説明に読めないよう限定する。新規SLNE導入不要。',
'No.33':'VVNのsubtree削除と自方式の親占有減少は共通点。差は対象Codec・実測条件付き学習・具体的意思決定として限定し、性能/新規性の実証は別途必要。',
'No.52':'PDF40では量子化X0、PDF49ではAnchor X0。X0/A0/Y0へ分離する。後段点数保持はAnchor基準。',
'No.54':'現版表2.3 PDF38のcaptionに提案手法が残る。既存VVNの引用結果である旨へ修正。',
'No.56':'現在f_thetaは式3.5のActorと式4.3の前処理全体に重複。現式3.14は百分率、half comは対数。B_exactとB_totalの主/side範囲を明記。',
'No.57':'現式3.15の負のコスト=報酬、half uは最小化コスト。r=-uを明示しBD-rateとは区別。',
'No.69':'現稿PDF54はpc_errorによる品質測定と記され、旧文字化けは未検出。旧指示の置換は不要。',
'No.70':'現稿はAdam使用という別の設定になり旧AdamW重複文は未検出。旧誤字修正は不要だが設定の不一致はP02。',
'No.74':'Foundation/Codec/GT等の絶対パスは残る。既定値を維持した設定層へ移す案。重み自体の再訓練は不要。',
'No.77':'GitルートmyNet直下にREADME/LICENSE/requirementsは今回の限定確認で見当たらない。親MasterExのrequirementsやSparsePCGC内LICENSEはMyNet本体の代用ではない。',
'No.78':'原報告の17GB/7空ファイルを現在の実数として再利用しない。現木の正確なサイズ集計は未実施。公開除外とサーバ削除は別。',
'No.79':'外部CodecのLICENSEと各重みの再配布許諾は別。pointops等の現在権利台帳は未完了。許諾不明は公開可としない。',
'No.80':'原指摘は「任意PLY入口を用意するか、登録制限を明記」の二択。提出対応は制限の明記でも可能。一般適用を主張するならadapter整備が必要。'}
for r in rows:
 k=r['指摘番号'];r['教授が問題視する理由']=r['指摘の正確な要約']+'が旧稿と実装/実験または学術的根拠の間で整合しない、もしくは記載が不足しているため。'
 if k in notes:r['最新実態と差分']=notes[k]
 if k in ['C9','C8','No.80']:r['状態']='D'
 if r['共通問題ID']=='P01':r['必要作業']='論文のみ修正'
 if k in ['C1','C2']:r['必要作業']='著者本人による対応'
 if k=='C11':r['必要作業']='公開環境の整備'
 if k=='C8':r['必要作業']='論文のみ修正'
 if k=='No.28':r['必要作業']='修正不要'
 if k=='No.74':r['必要作業']='コードのみ修正'
 if k=='No.80':r['必要作業']='論文のみ修正'
with (p/'02_issue_matrix.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
counts=dict(primary_status={k:sum(r['状態']==k for r in rows) for k in 'ABCDEFGH'},work=dict(collections.Counter(r['必要作業'] for r in rows)),total=len(rows),raw_review_items_checked=97,notes='主状態・主作業を各1件計上。副状態と今後の任意作業は重複加算しない。全項目解決済みという意味ではない。')
(p/'matrix_counts.json').write_text(json.dumps(counts,ensure_ascii=False,indent=2))

(p/'01_summary.md').write_text('''# 二次調査の結論（原本差分照合）

## 結論

最重要は**論文の版そのものが違う**ことである。チェック報告は2026-12-26署名Jackの18ページで、対象を2026-12-25版78ページ・commit d33a140と明記。今回提供論文は68ページ、CreatorはTeX 2026.12.24:1826、CreationDateは12月25日。日付が近くても同一版とは判断できず、旧78ページの原本は未提供。

現論文第3章はRoute10型の6出力Actor/Scorer、3.4以降はRoute8型の逐次PG、4章は明記されたRoute8 78更新、結論は別の20Episode/2000Step/Amount共有実験を述べる。式は現版3.1–3.17までで、旧式3.26–3.43、旧図3.17等をそのまま適用できない。最優先は版・手法・実験の三者を一つへ揃えるP01/P02である。

教授の報告PDF2/11/16は共同学習を必須として要求していない。「実装へ説明を合わせる」ことが目的であり、むしろ旧稿の共同学習記述の撤回を推奨している。教授対応のためだけにjointやSLNEを導入する根拠はない。

## 新たな実測資料

一次調査の再集計はせず、新たに保存済みvalidation.csvを参照した。4000更新の固定/開発Akimaは−3.386197/−4.025903/−3.524555/−4.401855%。旧正式Route10の4値に対してすべて悪い。最新halfの重みが旧最高を上回ったとは報告できない。初期halfの同じ正式4指標が未計測のため、この差を全て学習の影響と断定もしない。

現表4.4の30/54/78更新の指標はRoute8 self_20261205_2120のselection_historyとCheckpoint記録へ追跡できた。旧表4.4のPlan768の数値や旧図4.4とは別である。詳細は03とroute8_table44_source.json。

VVN同フレーム3件はサーバ上に存在した。VVN原PDFはTIP巻35/開始頁1052/DOI記載を持ち、掲載体裁資料として同定できる。一次調査の「TIP版は未確認」はこの範囲で訂正する。出版社配布ファイルとのbyte一致まで確認したわけではない。原報告は著者説明の不存在を断言せず出典確認を求めている。

ricardo frame0108の無編集基準4560→4576bitsを原baseline_curve.jsonと主/sideファイルサイズで確認した。sideは73byte固定、主streamが497→499byte。新しいhalfのhybrid全9系列のricardo再評価はない。

## 正式設計の暫定推奨

**案A：halfを保持し、転移・残差適応として正しく限定する。** ただしこれは設計の暫定推奨であって4000更新重みの正式採用を意味しない。条件は、同一正式4指標の非劣化と学習前後比較、追加編集と学習の寄与の提示。条件未達の間は保護した旧最良Checkpointを維持する。B/Cの再訓練を先に始めない。

## 全97件の状況

原報告のC1–C17/No.1–80を番号・報告PDFページ付きで全件抽出し個別台帳へ照合した。状態件数は下記。これは全97件が解決したという意味ではない。旧78ページ原本不足、祖先モデル学習歴、出版権利等は未解決として残す。

'''+json.dumps(counts,ensure_ascii=False,indent=2)+'''

## 再利用と保護

一次のモデル比較・Git履歴調査は再実行せず参照した。追加診断は保存済み特徴1セットのCPU確率計算、依存Checkpointのstate規模、既存評価JSON/CSV、PDFテキスト照合のみ。GPU forward/符号化/新規訓練なし。既存ソースと一次資料のSHA確認はintegrity_after.json。稼働中Runは自然に進行するため、その変化を本調査による変更と誤認しない。

## 読む順序

1. 06_design_decision.md：採用判断
2. 02_issue_matrix.csv：97件の原文・個別対応
3. 03_thesis_corrections.md：具体的な改稿
4. 04_code_corrections.md：必須/任意を分けた将来コード計画
5. 05_experiment_plan.md：最小の追加検証
6. 07_unresolved.md：未確定事項
''')

(p/'03_thesis_corrections.md').write_text('''# 論文の具体的な差分修正

ページは今回の68ページPDFの物理ページ（末尾の印字番号と一致する範囲）を用いる。旧報告のページ・図式番号と区別する。原文はthesis_pages.txt、教授原文はreview_pages.txtと02の「教授原文抽出」列を参照。元PDFは編集していない。

## P01：版・結果の出所

- PDF40–49：19→24→6のActor、23→24→2のScorerとMerge/RestoreはRoute10系の説明。
- PDF49–52：PG、Family×候補の2段確率、最大3回の逐次編集、温度2/ε0.10/entropy1e−4/Adam1e−4/clip5は現在halfではない。
- PDF59：現表4.4は固定Validation選定指標0/30/54/78更新。Route8 self runの30/54/78の非丸め指標−0.8146468723801563/−1.0054014803296936/−1.528437383503501、および明示的checkpointパスと対応。candidate_000078.pthのSHAはroute8_table44_source.jsonに記録。単なる丸め一致だけでなく選定記録・step・実験名の記述も一致する。0行のcriterion再構成式の完全照合は未完了。
- PDF60：表4.5の見出し自体がRoute8自己探索学習。表4.6は8i固定Validation初期と78更新のD1/D2。D2が−3.973693→−3.473740へ悪化している。改善を両軸へ一般化しない。
- PDF61–62：FineAdd66/70と表4.8 Route8/Route7/Teacher RDOは現在halfの編集統計・性能ではない。
- PDF63–64：20Episode/2000Step/Amount共有の結論は第3章・第4章とも統一されていない。現在halfの結論として流用しない。

旧78ページ版の表4.4の3系列値と図4.4については、そのPDF/元画像がなく出所確定を保留する。今回PDFには図4.4がなく、現表4.4は内容が違う。教授のPlan768同定を現表へ移植しない。

## 第3章の全構成・式の対応

|現PDF・対象|一致/不一致|改稿方針と根拠|
|40 3.1/図3.1|部分一致|固定基本編集→後段→Plan統合の依存関係を明記。最終一括適用と内部複数判断を分ける。first_planner/shared_policy/planは一次参照|
|40–42 X0/X1/X2・式3.1|部分一致|階層生成は維持。X0をOriginal量子化、A0をAnchor、Y0を最終集合へ分離|
|42–45 3.2・式3.2–3.4・図3.3–3.7|基本の集合操作は一致|後段のN0/N1保存はAnchor比。Scale/複数移送・衝突条件も明記し、全X2セル数固定とは書かない|
|46 3.3.1 19特徴|不足|一次の特徴順表を引用。入力特徴とGT品質教師を分離|
|46 式3.5/図3.8|half残差がない|継承W1/W2固定、追加6×24の残差だけ更新と図示。全630重みを学習すると説明しない|
|46–47 式3.6|priorと実際の探索がない|継承logit+残差+固定priorを明記。half通常候補はgreedyで、訓練の介入教師/最終採択の探索を別記|
|47–48 式3.7 B_exact|概ね対象一致、範囲説明要|SOPA payload/管理・coarse・side584bitsの範囲を実物主+side計数へ対応。定数項の導出の完全照合は未了|
|48 式3.8|Scorerの100 ln(Bi/BA)として維持可|Anchor相対のプレビュー値とOriginal基準の研究コストを別記|
|48 式3.9|代理特徴の区別は正しい|Anchor参照の4幾何特徴をMPEG D1/D2そのものと混同しない記述を維持|
|48–49 式3.10/図3.10|構造は一致、学習対象が違う|Scorerϕは継承固定。状態価値Criticとは説明しない|
|49 式3.11–3.13|決定的採択と整合|最大2候補、min二軸>0、Keepを明記。Keep集合はAnchor A0とする|
|49–51 3.4・式3.14|半版のcomと不一致|百分率と対数のどちらを表示/最適化するかを分離。現在half comはln比|
|50 式3.15|worstのみで不一致|現在half u=0.5mean(c)+0.5max(c)、r=-u。範囲外処理もstatus付きで記載|
|50–51 式3.16–3.17|現在halfでは未使用|PG/Entropy中心の説明を有限部分集合Iの期待RD+初期KLへ置換。後述式を使用|
|51 パラメータ更新|不一致|AdamW一つ、追加144対象、WD0、clip1、LR0.01、後半倍率。観測ヘッドも更新と書かない|
|52 Algorithm1|halfと別アルゴリズム|逐次3行動PGを、第一候補の一判断へ介入→最大3分岐Actual→部分正規化リスク→更新に置換|
|52 推論|選択にGT品質を使わない旨は一致|ただし実行入口はnative_curve/品質準備も呼ぶ現実を明記。純粋な任意PLY入口はまだない|

提案するhalfの説明式：\n
\\[h(z)=\\tanh(W_1z+b_1),\\quad l_k=w_k^Th(z)+b_k+\\delta_k^Th(z)+r(z).\\]\n
W1/wk等とpriorは継承固定、δkのみ学習。priorはadaptive_actor.py:32–33の−被覆/距離/Keep・階層・成功近接項で、合法性制約ではない。\n
\\[c_m=\\ln\\frac{B(Y)}{R_m(q_m(Y))},\\quad u=\\tfrac12\\operatorname{mean}_mc_m+\\tfrac12\\max_mc_m.\\]\n
\\[\\tilde p_i=\\frac{p_i}{\\sum_{j\\in I}p_j},\\quad L=100\\sum_{i\\in I}\\tilde p_i u_i+0.02D_{KL}(\\tilde p_0\\Vert\\tilde p).\\]\n
Iは最大3の実測分岐に限る。候補集合2件やKeepを含む全選択空間の厳密期待値ではない。Scorer採択を介した最終期待RDと同値とも主張しない。

## P04：第4章で不足する「現在half」の情報

|現在の対象|入手可能な既存資料|不足・修正|
|54 表4.1|現在と同じ9幅/AE0/SR2|維持。SLNE=0の説明は整合|
|55 表4.2|myOA_package_versions/Native契約|主訓練Torch1.11とNative Torch1.10の二環境を記載|
|55 表4.3|一次active_config|全てhalf設定へ。現在はRoute8設定|
|59 表4.4|Route8選定記録は追跡済み|halfの結果へ無断改名しない。half表はruntime_validation.csvと初期評価から作る|
|60 表4.5/4.6|Route8 source記録|現在halfの学習実績ではない|
|61 4.5.3|half Step CSVにfamily/plan/cost/新規数あり|同条件でMerge/Restore/Keepと編集点数を再整理。選択回数と適用回数を区別|
|61–62 表4.7/4.8|Route8の比較とTeacher oracle|現在halfは別表、無編集/基本のみ/追加込みを同フレームで比較|
|RD曲線・品質点表|評価ディレクトリpoints/result.json|現在halfの全9点表と図が必要。学習/固定/開発/Testの用途別に分ける|
|PCHIP|各summaryで補助計算可能|Akimaと同じ9点で列を載せる|
|複数seed/時間|現Run一seed、時間列/Validation経過あり|限界を明記するか最小対照を実施。異cacheを速度比較に使わない|

## P05：VVN/SOPA/SLNEと誇張の修正

報告C9/No29は「TIPで確認し、なければ自分の考察」とする条件付き指摘。vvn_local.txt:1/71で掲載体裁とDOIを確認でき、445以降に著者説明は存在する。出典を示した著者説明は維持できるが、SOPAをダウンサンプリング演算そのものと説明せず、AE0の本方式でSLNEが稼働すると読める文章は限定する。現PDF54のSLNE=0説明は維持する。

現PDF38表2.3の「提案手法」captionは既存VVN結果の意味へ修正。VVNにもスケーリング/局所Prune/subtree/点操作があり、「局所編集するから新規」という区分は避ける。現在方式との差は対象Codec、実測部分期待リスク、条件付き合法生成/固定prior/学習残差の関係として限定する。これだけで優越性は実証されない。

## P06/P07/P08：個別の文言・参考文献

以下は各番号を省略しない具体的な修正台帳。原報告の要約と現版の検索ページを併記する。書誌の最終DOI照合や図内文字未確認のものを解決済みとはしない。

|番号|現PDFページ|指摘要約|修正方針|
|---|---|---|---|
'''+''.join(f"|{r['指摘番号']}|{r['現論文PDFページ']}|{r['指摘の正確な要約']}|{r['最新実態と差分'] if r['指摘番号'] in notes else r['対応方針']}|\n" for r in rows if r['指摘番号'].startswith('No.') and int(r['指摘番号'][3:])>=34 and int(r['指摘番号'][3:])<=71))

(p/'04_code_corrections.md').write_text('''# コード修正計画（編集は未実施）

P0はまず論文/結果の整合であり、Network変更と混同しない。詳細な原指摘との関係は02共通問題ID。

|優先・ID|番号|ファイル/関数|具体的な将来対応|互換・訓練/推論・時間・性能|
|P0 P01/P02|C1–4/No1–6/24|Run manifest、shared_run.checkpoint、評価出力|採用設計・source SHA・checkpoint SHA・split hash・図CSVを一意記録。論文だけなら手動manifestでも可|既存重み/更新式を変えない。記録I/Oだけ。再訓練不要|
|P1 P09 入力|No80|shared_run.names_for/result_row、planning_input.Corpus.state_from、shared_input.Corpus|登録制限の明記で提出対応可能。任意PLY主張を維持する場合のみentry adapterを追加。origin/voxel/peak/点数/コンテンツIDを引数化|重み維持。元入力の量子化・集合/stream回帰が必要|
|P1 P09 純推論|No80/22|state_fromのnative_curve呼出、result_rowのoutcome、Environment.quality|Actor/Scorer選択に不要なOriginal9点RD・法線・MPEG評価をtraining/evaluate側へ分離。Native bits/SR代理は残す|推論へGT品質を戻さない。feature/順位/Plan/stream一致を確認後のみ採用。学習の評価基準は変えない|
|P1 P09 パス|No74–76|route9_online.foundation、route9_allseries.baseline、shared_run.ORIGINAL/worker/metric定数|既定を現環境パスにし、config/CLIから根を差し替える。モデルファイルhash検査は維持|Checkpoint形式変更不要。旧コマンド回帰、誤重みをロードしない検査が必要|
|P1 P09 公開|No72–79|repo README/LICENSE/環境例/manifest|二つの環境、取得先、非配布重み、評価CSV所在を記載。公開用キャッシュ除外リストを準備|サーバ実験データは削除しない。配布許諾不明をMIT等に推定しない|
|P2 条件付きリスク|C3/No2|counterfactual.update/select|実装バグと断定しない。Iの外/Keep/第二候補・固定Scorerとの目的差を明記し、まず固定条件でRegret/候補品質を評価|有限部分集合最適化の制限。PGへ戻す必要性は未証明|
|P3 学習対象拡張|C3–6/No1/18/21|shared_runのlearn/cf_learn、Optimizer群|Aが適切な学習でも改善不足と確認された場合にだけ、Scorer等の一要素を追加して比較|現在4000は正式基準未達。未知の性能/時間は予測値と明記。旧最良を維持|

## 任意PLYの依存関係

names_forは登録split/seriesだけを受ける。state_fromは推論でもnative_curve(name)を呼び、result_rowは選択後のActual outcomeを求める。したがって「選択にGT品質を使わない」と「実行時に法線/9点RDの準備が要らない」は同じではない。入力点群自身の幾何を参照することは外部の正解Plan参照ではない。

新adapter案の仕様（未実装）：`python train.py --test_route 12 --mode infer-ply --input PLY --voxel Q --origin x y z --peak R --checkpoint CKPT --output DIR`。これは現在通るコマンドとして案内しない。元NN/固定prior/grammarを維持し、登録名依存だけを除く。

## 依存Networkの不足分調査

一次のfirst/secondパラメータ表を再集計していない。追加でprotected観測42と外部Codecのstate_dict形状・SHAをdependency_checkpoint_inventory.jsonに保存。観測627325、SOPA1251217、SR209921、AE1499009は**bufferを含むstate Tensor数**であり、そのままParameter数と呼ばない。既存資料の観測Network全Parameter625792との違いもこの区別が必要。学習管理表とは別の観測Networkを二重計上しない。

AE重みが保存されていることはAE0で実行されたことを意味しない。AEは現実行のactive総数へ足さない。SparsePCGCの正確な全Parameter（buffer除外）のクラス実体集計と祖先42の全学習履歴は未完了として07へ残す。今回はモデルを実行・変更していない。

## 環境・権利の差分

myOAはPython3.8.18/Torch1.11.0+cu113、NumPy1.23.5/SciPy1.8.1/Matplotlib3.7.5/Pillow9.0.1/Open3D0.17.0。MinkowskiEngineはmyOAのdistribution metadataでは見つからず、Native別環境である。protected/native_contract.jsonではNative Torch1.10.0+cu113。単一requirementsだけで両方を再現できるとしない。

GitルートはmyNet。親MasterExのrequirementsとSparsePCGCのLICENSEは存在するが、MyNet直下のREADME/LICENSE/requirementsは今回の限定確認では存在しなかった。現在treeの17GB・空7件は未再集計。第三者コード/重みの権利確認を完了したとは扱わない。
''')

(p/'05_experiment_plan.md').write_text('''# 最小の追加検証計画（今回は新規実験なし）

## 現データだけで先に完了する作業

E0（C1/C2/No5/6/24）：route8_table44_source.json、selection_history30/54/78、現PDF59–60を照合して旧Route8というラベルを確定。旧78ページ/図4.4は著者から取得。新規GPU不要。

E1（No11–19/22）：保存済み各point result.json/summaryとStep/Episode CSVから9点表・Akima/PCHIP・操作統計・時間を整理。現在の正式4値はruntime_validation.csvにsnapshot。異なる評価集合を合算しない。GPU不要。

E2（C8/No23）：ricardo_baseline_evidence.jsonを使用。幅2.5は4560bits=(497+73)*8、D1 54.9505/D2 56.1580、幅3は4576bits=(499+73)*8、D1 53.4639/D2 54.3849。frame0108の無編集曲線が対象。提案側rowは4448/4312bitsで別。2.5点が3点を支配することと、曲線関数のstrict妥当性を分ける。元9点を削除せずstrict無効・診断値・有効件数を併記。最新halfの同条件hybrid全9点を確認するまで、現象解消としない。

## 保存Checkpointを使う将来評価

E3（P02/P04、No18/24）：half更新0と正式4値が得られた保存Checkpointを同じ固定/開発フレームで比較。現4000値と旧Route10の差だけでは「学習が壊した」と断定できない。更新0の同じ正式全4指標が不足するため。

```bash
python -B train.py --test_route 12 --half-rd-policy --mode evaluate \\
 --run-root RUN --checkpoint RUN/initial.pth --group development --output NEW_INITIAL_DEV
python -B train.py --test_route 12 --half-rd-policy --mode evaluate \\
 --run-root RUN --checkpoint RUN/episode_0040.pth --group development --output NEW_UPDATED_DEV
```

上記は将来の構文案で、本調査では実行していない。入力は記録済みhybridと同条件。利用可能な既存結果を先に照合し、重複Actualを避ける。成功は固定/開発全4指標非劣化+少なくとも一指標改善、系列別悪化を隠さない。失敗なら旧最良維持。時間はCold/Warmで異なり、現ログではValidation初回1508.48秒/新規24件、4000回795.24秒/新規3件。同条件の将来所要時間をこの比率で保証しない。

E4（No18/21）：同一frame/q/codecで無編集/基本のみ/追加込み、重み固定/学習後を揃える。既存Route31や別フレームの値を引き算して相乗効果を証明しない。構成無効化はPlan/特徴の条件を明示し、初期の同等性確認後に実施。追加のみは分布外対照であり必要性証明と混同しない。

E5（No27）：複数学習seedは改善を主張する場合に必要。期限が合わなければ一seedの限界を明記して主張を限定する。新規長期訓練を本調査では始めない。

## VVN同条件比較

E6（C9/C14/No25/28–33）：以下の実ファイルを確認した。
- `/data/maejima/data/ground/8i/longdress/longdress_vox10_1300.ply`
- `/data/maejima/data/ground/8i/soldier/soldier_vox10_0690.ply`
- `/data/maejima/data/ground/MVUB/sarah/frame0023.ply`

ただし存在だけでは独立性・同条件比較の成立ではない。42/Root/Selector/Codec等の祖先学習履歴は未確定、VVN側のCodec重みSHA/完全条件/公開重みも確認できていない。今回はGPU評価せず、GT hash/peak/量子化/AE/SR/pc_error/法線/補間/共通範囲の比較manifestを先に作る。registered splitへ登録しただけで独立Testと名付けない。

現CLIは直接PLY未対応なので、存在しない`--input`を今通る評価コマンドとして提示しない。04のadapter後に専用manifestへ登録して上記evaluate/infer相当を実行する計画。VVN実装・重みの一次公開元は今回検索では確認できず、未公開/不存在と断定しない。同条件を揃えられない間は参考値比較に限定し、太字で優越を主張しない。

## 品質・時間の測定契約

cached_metric.py:44–46はOriginal GT fileA、最終復号fileB、GT normals inputNorm、resolution=entry.peak、singlePass0、hausdorff1、color0、dropdups2、neighborsProc1、averageNormals1、threads指定。法線は既存Reference側のprovidedまたは推定方式のreceiptを使い、条件が違うものを同一D2とみなさない。bppはOriginal点数、総bitsは主+side。キャッシュは復号byteとGT/法線/metric条件のhash付き。

既存Step時間にはNative、Actual、測定、候補特徴、Optimizer等があるが、SOPA/SR/Encoder/Decoder別の純推論時間が全て分離済みとは限らない。不足は同じフレーム/重み/行動/backendでcold/warm各数回、GPU同期範囲を明示して平均/中央値/p95を測る計画。学習BackwardとMPEGは純推論前処理から分離する。
''')

(p/'06_design_decision.md').write_text('''# 正式設計の暫定判断

## 原報告が求めるもの

報告PDF2は標準/Planのどちらを論文に採るかを選び、いずれも実装にない共同学習の主張を直すよう求める。PDF11 No1も実装どおりへ改稿、PDF16の順序も結果の版確定が先。したがって共同学習自体を学位の必須条件とする指示ではない。学術的に不正確な記述を避ける要求である。

|案|指摘対応・妥当性|性能・学習証拠|変更・時間・リスク|判定|
|A half維持|学習対象を144残差へ限定して説明すれば整合可能。少数パラメータという理由だけでは欠陥でない|保存済み短期同条件の局所改善は一次参照。ただし4000正式全4値は旧最良より悪い。全体学習/汎化優越は未証明|Network変更・再訓練不要。論文第3章学習/第4章/結論は大幅整合が必要|**暫定推奨**。現在4000重みを正式採用する意味ではない|
|B 必要部分だけ拡張|固定Scorerとの採択不整合や保持が実測上の主因と判明した場合に有効|現在は比較不足。priorが全てを支配するという証拠もない|重み/学習対象変更、短期アブレーションと正式評価が必要。中リスク|Aの評価・原因分析の後|
|C 既存共同学習|基本編集も学習する目的を研究主張に残すなら候補|joint実装存在と有効性は別。過去短期で安定非劣化未達は一次参照|二段PG/credit/勾配集中、旧能力破壊リスク。再訓練・評価時間は大|論文へ合わせるだけでは選ばない|
|D 旧正式Route10を主、halfを追加研究|既存正式性能と証拠は強いが、現在方式という依頼意図とは異なる|保護した固定/開発4値を維持できる。halfの学習改善を代用はできない|結果出所は整備しやすいが論文対象の著者判断が必要|提出期限上の代替案。旧Route8へ戻す必要はない|

Aの採用条件：同一条件更新0→学習後の正式4指標、固定重み・同じ探索日程の対照、基本/追加/学習の寄与、訓練外評価を提示し、既存最良より悪い重みで置換しないこと。これが揃わない場合、手法を『性能向上を実証した完成版』とせず、転移適応の限定的実証/予備結果として結論を抑えるかDを著者と選ぶ。

## 条件付きリスクの技術的制限

counterfactual.py:110–149は第一提案のtraceから一判断を選び、元index/上位logit/ランダムまたは近傍を最大3件実測する。そのI上で確率を再正規化。推論の最大2完成候補とは異なる集合で、KeepはIに含まれない（allow_keep=False）。第二提案は第一Sourceをbanするが、その集合全体を同じ目的で列挙学習してはいない。

Scorerは固定で、教師コストが良い候補も採択されない場合がある。部分期待リスクと最終Scorer付き選択の期待RDは同じ目的ではない。KLは初期Actorの同じ部分集合上の分布であり、全状態の最終編集集合の保持を保証しない。未測定候補のコストをゼロとしたり、Iの最良を理論上限と呼んだりしない。

これは設計上の制約であり、ただちに実装バグ/PGへの回帰の理由とはしない。過去短期のRegret後退と最新正式4値の未達は実用上の懸念だが、初期正式評価と同条件分解が必要。

## priorと残差

conditional_probability_diagnostic.jsonは保存済み1000更新の一特徴集合（4選択）だけをCPUで再評価。継承+priorと残差付きでKL=0.072077、prior span=0.09に対して残差span=1.03334。Networkが全く無視されているという一律の結論には反する。一方argmaxは3のままで、これだけで編集変更やprior非依存の有効性を証明しない。同条件priorなし対照の既存証拠は今回見つからず、priorを除く提案はP3へ留める。
''')

(p/'07_unresolved.md').write_text('''# 未解決・著者判断・完了範囲

## 全97件について

教授報告原本の全C1–C17/No1–80は抽出・確認した。CSVに原文/報告PDF頁/現版対応/作業/共通問題IDを個別記録した。すべてを解決済みとはしていない。状態件数のH2件は旧版表/図の歴史的出所を意味し、原報告をまだ読んでいないという意味ではない。

## 追加資料・判断

1. 旧78ページ版論文と旧図4.4元PNG/CSV/作成スクリプト。現在68ページ版とは同一でなく、教授の旧表4.4/Plan768との対応を最終確定できない。
2. 表4.4初期0行−0.647940の統合criterionの完全再構成。30/54/78はselection_historyと候補重みパスまで追跡済み。
3. 祖先観測42、Root、Actor64、Selector64、Codecの全学習フレーム履歴。現train loot1102/redandblack1650/david0054、校正andrew0079/phil0061、internal longdress1251/soldier0638等は既存定義で確認できるが、祖先全履歴なしに未知系列・VVN3フレーム独立性を保証しない。
4. half更新0の正式固定/開発4指標と最新重みの同条件評価、複数学習seed、held-outの学習効果。稼働中のログ変化は追跡調査でなく今回の完了snapshot4000に限定。
5. 外部Codec・観測モデルの正確なParameter数とbufferの分類、層構成の最終図への統合。state Tensor規模は追加調査したがParameter数と混同しない。
6. VVN公開実装/学習済み重みの一次配布元、VVN側Codec checkpoint/評価条件の完全一致。検索で一次URLを確認できなかったことを不存在の証拠にしない。書誌は[PubMed](https://pubmed.ncbi.nlm.nih.gov/41605149/)のDOI/巻頁とも一致する。
7. 第三者コード/重みの配布権利、現在treeの17GB/空7件の正確な再集計、Native環境の完全依存一覧。MyNet直下の公開再現ファイル不足は確認したが、法的な配布可否は推測しない。
8. 表紙・概要の別ファイル、生成AI利用申告、大学規定、正式類似度検査。著者・所属機関の対応事項。報告PDFのCreatorがClaude Docsというだけで、論文著者の利用状況を推定しない。

## 追加質問を想定する点

|質問|新たな理由|現時点の回答・必要作業|
|なぜ論文の最終モデルが78更新なのに実行は4000更新か|Route8結果とhalfの混在|異なるRun。03の出所を説明し正式対象を選ぶ|
|共同学習をやめると教授の要求に反するか|原報告の意図|整合要求であり共同学習必須とは読めない。06参照|
|期待値なのにKeep/第二候補がないのか|Iと2候補の混同|有限部分期待であることを明記。全方策期待と呼ばない|
|なぜ重みが変わっても性能が良くないか|残差spanと同一argmax、正式値未達|確率/argmax/候補/採択/BDを分ける。05 E3/E4|
|最新4000が旧正式最良か|best_axesの診断ラベル|全4指標では未達。diagnostic bestを正式bestにしない|
|任意PLYにGTが必要なのか|state_fromがnative_curveを呼ぶ|選択へのGT入力と計測準備依存を区別。04で純推論を分離する案|
|VVN同一フレームがないから比較不能か|サーバに3ファイル存在|取得自体は可能。重み/設定/独立性が未確定|
|SOPA/SLNE説明は著者らの主張でないのか|TIP体裁PDFに該当記述あり|原著への帰属は可能。ただし自方式AE0の説明に転用しない|

## 保護

一次報告・既存台帳・ソースは編集しない。GPU forward、新規訓練/符号化、既存実験の停止/再開、Pushなし。phase2内の抽出・診断・報告だけを新規作成した。コード/一次資料のSHA前後はintegrity_after.jsonで検証する。
''')
print(counts)
