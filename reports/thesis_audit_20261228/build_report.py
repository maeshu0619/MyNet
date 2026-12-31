from pathlib import Path
import json,csv,hashlib
p=Path(__file__).parent;b=p.parent.parent
fields=['指摘番号','章節式図表','教授の原文','旧Route10','最新Route','証拠','実行時確認','状態','論文修正','コード修正','追加実験','性能影響','推奨対応','優先度']
with (p/'issues_C1_C17_No1_No80.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
 for k in [f'C{i}' for i in range(1,18)]+[f'No.{i}' for i in range(1,81)]:
  w.writerow(dict(zip(fields,[k,'原資料未確認','チェック報告書未入手','原文との対応未照合','本文の横断調査を参照','本報告書と監査receipt','項目原文未照合','H','原文照合後に判定','今回は変更禁止・未実施','原文照合後に判定','未判定','原文を取得し1対1で対応させる','最優先：原資料取得'])))
receipt=json.loads((p/'learning_modules.json').read_text())['modules'];m=json.loads((p/'checkpoint_analysis.json').read_text());table=[]
for n,v in receipt.items():
 actual=m['modules'].get(n,{})
 table.append(f"|{n}|{v['total']}|{v['trainable']}|{v['total']-v['trainable']}|{actual.get('changed_tensors','未確認')}|{actual.get('delta_l2','未確認')}|")
text=r'''# 修士論文チェック対応・読み取り専用調査（一次報告、未完了）

## 第1章：調査の結論

教授のチェック報告書原本と2026-12-25版修士論文PDFは、attachments、workspace、referenceで確認できなかった。ユーザーが要約した指摘は利用できるが、C1〜C17・No.1〜80の全文・対応ページは不明。**全97指摘を確認済みとは扱わず、全件照合の完了条件は未達**である。ファイル所在を問い合わせ済み。

最新の実行はPID 1897773の`python -B train.py --test_route 12 --half-rd-policy --resume --run-root /data/maejima/log/20261228/MyNetwork_train/SparsePCGC/110500_route12_ruvdui0b --episodes 100 --validate-every 10`だった。フォルダ更新日時が新しい113234のRunを最新訓練と誤認しない。

重要：この実行は共同学習ではない。基本編集とScorerは凍結、後段Actorの追加144重みだけを学習する。初期と保存済み1000更新Checkpointの比較で、変更されたモジュールはsecond.actorのみ、変更Tensorは5、差のL2は8.1474323。Optimizerはsecond一つ。共同学習の別経路が存在することを、現在のRunの共同学習の証拠にできない。

ローカルHEADと`git ls-remote origin`の公開main/HEADは共に`19cb26e1f705477c94f6016abf99233eb5af8e72`。現在はRoute12の52ファイルがGit追跡対象であり、「Route12は公開されていない」という過去の判断をそのまま流用してはいけない。一方、planning_input.pyに未コミット差分、count_metadata_tests.py等に未追跡ファイルがある。公開HEAD一致は作業ツリー全体の一致を意味しない。

## 第2章：教授の全指摘事項への対応表

[97件のCSV台帳](issues_C1_C17_No1_No80.csv)を作成した。番号を欠落させず登録したが、原文未提供のため全件H（情報不足・原文未照合）である。これは97件の内容調査完了を意味しない。ユーザーの要約に基づく横断的所見を以下に示す。原本入手後に、各番号の原文・章節・状態A〜H・証拠へ個別に展開する。

|要約に対応する論点|現在確認できた所見|暫定的な対応|
|C3〜C6、No.1/20/21：共同学習|最新halfでは基本編集とScorerが固定。別のjoint経路あり|現在Runについて共同学習と書かない。別実験の有効性は追加照合|
|No.2/3/4/47/56/57：損失|最新halfは条件付き実測期待RD＋KL。現在の主目的はPGではない|最新Runの式へ修正。別Routeの係数を混ぜない|
|No.8/9/21/33/48：priorと役割|固定priorと合法生成器を継承|学習残差と固定priorを別記。prior除去は今回はしない|
|No.80：任意PLY|現CLIは登録名・split指定中心|任意PLY入口の追加候補。実装済みとは判断しない|
|C1/C2/C10/C11等：表4.4/図4.4|元論文図表と原報告未入手|数値の近似一致だけで出所を断定しない|
|データ独立性|formal Validationをbest選定に利用する実装|完全な独立Testと呼ばない|

## 第3章：最新Networkの全体構成

`train.py:20–36` → `experiments/route12/run.py:main`の`--half-rd-policy` → `shared_run.main/train` → `counterfactual.update`。README名よりこの実行分岐とactive_config.jsonを優先する。

```text
Original P → 量子化X → 継承観測/Root/基本判断 → 基本Plan
 → Overlay/占有・局所特徴 → 後段Actorで最大2候補
 → Native/SRプレビュー → ScorerによるKeepを含む採択
 → Plan合成 → Xへの最終一回適用 → SparsePCGC → 最終復号
```

最終適用一回と内部判断一回は別。first_planner.first_forwardにはRootプレビュー、複数の基本候補比較が残る。shared_policy.proposalsは最大2回proposeを実行する。Codecプレビュー配列を生成し、すべてが疎Planだけの処理という説明は不正確。

パラメータ数は実行Runのlearning_modules.json。固定数は全体−学習対象。変更Tensor数と差はCheckpointのstate_dict（bufferも含む）比較なので、パラメータ数の集計とは区別する。

|モジュール|総パラメータ|学習対象|固定|変更Tensor数|差L2|
|---|---:|---:|---:|---:|---:|
'''+'\n'.join(table)+r'''

層repr・次元の原情報は[learning_modules.json](learning_modules.json)に保持。後段は19→24 Tanh→6の継承Actor630パラメータに6×24の残差を追加。Scorerは19+4→24 Tanh→2。全Networkの層・特徴順は本receiptとshared_design資料を突き合わせる必要があり、現Runが全層を更新したと説明しない。

## 第4章：最新の学習方法

根拠：shared_run.py:553–600のrequires_gradとOptimizer、counterfactual.py:33–47/168–199、adaptive_actor.py:18–36。

最新設定：learn=second、cf_learn=actor、cf_core_trainable=False、cf_basis=trunk、cf_width_support=True、cf_estimator=expected、cf_kl=0.02、second_lr=0.01、weight_decay=0、clip=1、observer_every=0。cf_greedy_prefix=True、lock_first_exploration=True、探索率0.45→0.08（予定半分まで）、horizon=10000、100Step/Episode、Validationは10Episodeごと。

実測値の研究コストは
\[
 c_m=\ln(B(Y)/R_m(q_m(Y))),\quad
 u=\tfrac12\operatorname{mean}_m c_m+\tfrac12\max_m c_m.
\]
圧縮・幾何項の分離、範囲外censor/fallbackはinherited_training.outcomeと参照曲線処理の継承。範囲外値を厳密な同品質レート差として掲載しない。

現在の更新損失は実測した有限分岐Iに対する
\[
 L=100\sum_{i\in I}\tilde p_i u_i+0.02D_{KL}(\tilde p_0\Vert\tilde p_\theta),\quad
 \tilde p_i=p_i/\sum_{j\in I}p_j.
\]

未測定の候補へ教師を補完しない。Codecや整数編集へ通常の微分を通す方式ではなく、測定値を定数として条件付き確率を微分する。全行動空間の大域的期待RDに対する不偏推定や、BD-rate自体の微分ではない。

このRunでは基本PG、後段の通常PG、Scorerの0.15回帰・0.04順位損失は最適化の有効項ではない。cf_fitは計算/表示されてもactor-onlyではdetach×0。behavior_pg未設定のため、broad試験で追加した探索列PGも使用しない。Root KL=0.10や基本報酬α=.75、二つのAdamWという論文記述をこのRunの式として転記してはいけない。Entropyは監視であり、現目的にボーナスを加えない。

## 第5章：既存Routeとの比較

|設計|基本側|後段|現在Runとの関係|
|Route9|Root/分散Prune/Fine/局所Actor/Selector等|当時の編集系列|継承初期知識の出所|
|Route10標準|固定したRoute9側|条件付きActor＋Scorer|正式基準値の出所。Plan版と別|
|Route10 Plan|固定基本編集|完成候補の順位・回帰中心|論文表4.4の出所候補。未確定|
|Route11 inherited|継承二段の共同更新経路|PG等|実装存在と性能改善実証を分離|
|Route12 integrated/shared|疎Plan合成、後段共有等|複数の選択/学習オプション|共同学習を指定可能|
|現在half|基本固定|追加144重みのみ|実際に稼働中|
|broad＋behavior PG|基本固定|探索列PGも使用可能|独立短期試験。現在Runでは未使用|

commit_changes.txtはd33a140→HEADの変更一覧。公開履歴にはRoute11/12と資料が追加されている。local_diff.txtはその上の未コミット変更。公開・ローカル・稼働中のsource snapshotを同一視しない。過去RunにコードSHAが保存されていない場合は、そのRunが現在ファイルと完全同じだったかは未確定。

## 第6章：実験結果と学習効果

旧正式Route10基準：固定D1 −3.431876%/D2 −4.069209%、開発−3.536262%/−4.406932%。同条件全4指標の新しい最新値が揃わない限り、最新Runが超えたとは書かない。

前回の訓練2系列全9点：初期平均−4.017798/−4.025925%、half幅限定試験−4.043371/−4.047106%。これらは固定・開発各4フレームの正式指標とは異なる。既存summaryの数値であり本調査で再符号化していない。

broad＋PG16更新の固定単一点コストは−0.05534→−0.05650。百分率BD-rateではなく、全9点の成功証拠ではない。保存済みcheckpoint_analysisは1000更新時点の更新がActorだけだったことを直接確認したが、その重み差だけでは汎化・BD改善を証明できない。

ricardoは過去結果に非単調警告があり、strict8系列平均と非strict9系列平均は別。最新全9系列を再評価したとは扱わない。4560→4576 bitsの原CSV照合は未完了。

教授提示の表4.4の3系列数値・図4.4は、論文PDF、図の実画像、対応Run原データが未照合。768更新との一致は仮説に留める。

## 第7章：論文の修正事項

原文未入手のため、式番号の内容を勝手に割り当てない。以下はユーザーが指定した構成に対する修正候補。

|対象|必要な確認・対応|
|3.1全体構成|最終適用一回と内部二段の判断を分離|
|3.2基本Network|現在固定である事実、継承Checkpoint/事前学習を明記|
|3.3追加Network|固定合法空間・prior・学習残差・Scorer固定を分離|
|3.4/式3.26–3.43|PG中心の説明を現在halfへそのまま適用しない。採用対象を先に決定|
|Algorithm 1|実際の分岐・有限条件付き実測教師・単一Optimizerへ合わせるか、別の共同学習実験を論文対象にする|
|図3.17/18/20/21|図原本未確認。未使用分岐を実線の正式処理として描かない|
|表4.2|active_configと実行ログから条件を取得|
|表4.4/図4.4|現物・元CSV・Checkpointハッシュを先に確定|
|4.5各節|点コストとBD-rate、8系列strictと9系列参考、CPUとhybridを区別|

記号案：P=Original、X=量子化整数集合、A=基本Anchor、Y=最終編集集合、P_hat=最終復号。N0/N1は整数集合階層の点数。B_total=主＋補助物理bits、B_exactはSOPA確定長で対象範囲を明記。ΔBは比較対象を添字で示す。報酬r=−u、Scorerは二軸利得予測で状態価値Criticとは別。

## 第8章：コードの修正事項（提案のみ、今回は未変更）

|優先|箇所|提案|性能リスク|
|最優先|shared_run/receipt|実行source hashとCheckpoint・データ分割をRunへ固定記録|通常は小。新旧receipt互換注意|
|高|train/eval入口|論文対象の設計を明示フラグ/manifestで固定|アルゴリズム変更不要|
|高|任意PLY入口|登録データと分離した入力adapter・出力Plan/PLYを追加|座標・量子化・Native条件の回帰試験必須|
|高|パス設定|既存値を既定としてCLI/configから変更可能にする|パス変更で別重みを読まない検査が必要|
|中|学習設計|共同学習を研究上の必須条件にする場合のみ別対照を整備|性能破壊リスクあり。今回halfをjointと呼ぶ回避は不可|

## 第9章：追加実験の計画

まず原論文/チェック報告書の照合、次に既存CSVから結果の出所を確定する。新規訓練は現時点では開始しない。

A案：現在設計を維持し論文を現在halfの実態へ合わせる。低コストだが『全編集の共同学習』の主張は撤回/限定が必要。
B案：推論入力、設定、環境、manifest、評価の再現性を整備。Network重みは維持し、既存18条件と正式4指標を回帰確認する。
C案：科学的に共同学習の有効性を示す必要がある場合に限り、固定基本/固定後段/共同更新/更新なしを同予算・複数seedで比較。過去のgrad集中・破壊を再測定してから採否を決める。

評価CLI例（将来実行案、本調査では実行していない）：`python -B train.py --test_route 12 --half-rd-policy --mode evaluate --run-root RUN --checkpoint CKPT --group development --output NEW_DIR`。別バックエンドを混ぜない。固定評価は設計確定後に一回確認、独立Testは最後。

時間見積は新規Actual/キャッシュ割合で大きく変わり、現在の全評価の確実な所要時間は未測定。過去のwarm Step時間をcoldの全9点評価へ流用しない。CPU/GPU別にpilotで測る計画とする。

## 第10章：公開リポジトリと再現性・VVN

公開mainの参照先は[MyNet](https://github.com/maeshu0619/MyNet)。リモートrefとローカルGit objectが一致したことを確認したが、第三者のクリーン環境での再現は未実施。絶対パスの完全列挙、LICENSE/第三者配布可否、17GBキャッシュ/空ファイル7件の実数検証は未完了。削除・Push・履歴変更は一切行わない。

VVNはreference内の原PDFをpdftotextで読んだ（vvn_local.txt）。G-PCCを模倣する微分可能SurrogateとVVNを共同最適化する記述、ShapeNet訓練、longdress1300/soldier0690/sarah0023の記述を確認した。SOPA/SLNEを用いてSparsePCGCでの効果を説明する段落も原PDF内に存在する。したがって『その記述は原論文にない』とは判断できない。ただし当該PDFとTIP最終掲載版との版同一性を完全確認したわけではない。

書誌は[DBLPのTIP 35:1052–1065](https://dblp.org/rec/journals/tip/MaZWY26.html)とも照合。第三者要約を原論文の証拠には採用しない。VVNを『一様量子化のみ』と区別せず、スケーリング、局所Prune、点操作の共通点を認める。実Codecの測定を使う離散方策、SparsePCGC固有の占有/Native/SR、二軸の利得判断は差異候補だが、それだけで新規性・優越性を証明したとはしない。

実Codec条件：native_compact.py:14/36–37はAE0/SR2専用。downscaleを呼ぶ処理とSOPA確率モデルを区別し、ae出力がNoneである条件からSLNEを現在実行したと説明しない。主/side双方をレートへ含め、Original GTとのMPEG測定を最終品質として利用する。法線・pc_errorの全設定はcached_metric.pyのsnapshotを追加照合する必要がある。

## 第11章：今後の作業順序

1. 最優先：チェック原本と論文PDFを受領し、97件台帳の原文・ページ・根拠を埋める。
2. 最優先：論文対象を『旧正式Route10』『現在half』『共同学習試験』のいずれにするか決める。性能・式・ログを一つのmanifestへ結び付ける。
3. 高：表4.4/図4.4の元CSV/画像/Checkpointを確定。現在の数値へ勝手に置換しない。
4. 高：分割・モデル選択履歴を全継承Checkpointまで遡り、未学習フレームと未学習系列、Testを区別する。
5. 中：既存データでアブレーション・編集統計・時間を整理。不足分の評価だけ追加する。
6. 低〜必要性確認後：共同学習・prior除去・特徴改変。論文へ合わせるだけの性能破壊を避ける。

## 第12章：教授への説明資料（暫定回答）

- 『現在全体を共同学習しているか』：現在稼働halfは否。追加144重みのみ。別joint実装と混同した説明は修正する。
- 『Networkが何を学んだか』：後段条件付き判断の残差。初期→1000の5Tensor差は確認。BD改善の一般化は別検証。
- 『固定アルゴリズムだけで同じか』：合法生成器・prior・継承基本編集の寄与が大きい。固定重み対照が必要。
- 『実Codecから微分するのか』：否。測定RDを定数にし条件付き分布を最適化する。
- 『なぜ二段か』：継承能力の保持という実装上の理由があるが、最適性を証明したわけではない。
- 『独立評価か』：モデル選択に使ったformal Validationを独立Testとは呼ばない。
- 『VVNとの差は』：単なる局所編集の有無ではない。Codec/Surrogate/学習信号/入力と処理を原文と比較する。
- 『既存最良を守れるか』：現モデルを上書きせず、同一条件4指標の非劣化を採用条件とする。新モデルの性能を事前保証はしない。

### 未完了事項

全97件原文、論文全式図表、768更新の数値出所、全Checkpoint学習歴、全パス/ライセンス/データ利用履歴、VVN同フレーム再現、最新正式BD-rate等は未完了。**本資料は完全調査済み報告ではない。** 原資料入手後に続行するための、根拠付き一次調査と不足一覧である。
'''
(p/'report.md').write_text(text)
before=json.loads((p/'source_sha_before.json').read_text());changed=[name for name,h in before.items() if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h]
(p/'source_integrity_after.json').write_text(json.dumps(dict(changed_existing_sources=changed,notes='Active training logs/checkpoints may legitimately change due to the existing process. Copied episode_0010 is the fixed audit snapshot; no process was stopped.'),indent=2))
print('Report created; existing source changes:',changed)
