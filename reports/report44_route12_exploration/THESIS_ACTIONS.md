# 現68ページ版へ反映する最小修正

教授の旧78頁版と、提供された現68頁版を混同しない。PDFのSHAと不変確認は `review_provenance.json`、97件個別の原文・PDF頁・現版対応は `02_issue_plan.csv`。本文/PDFは今回編集していない。一次・二次調査のhalf採用案は歴史的説明であり、今回の正式なfull-BD仕様ではない。

|現68頁版|維持できる部分|必要な修正|
|---|---|---|
|PDF40、3.1/図3.1|観測→基本編集→追加編集、構造階層|観測Encoder/操作head/Adapterを含めたfull共同学習を追加。内部複数の候補生成・仮編集と、元入力への完成Plan一括適用を区別|
|PDF40–45、3.2、図3.3–3.7、式3.1–3.4|Voxel集合、移送、Merge/Restore、合法性の図|X0=元の量子化集合、A0=Anchor、Y0=最終集合を統一。後段N0/N1保持はAnchor比で、基本Count/観測Pruneが元入力の絶対点数を変えないという意味ではない|
|PDF46、3.3.1、式3.5/図3.8|ActorのMLP説明|継承Core630＋Residual144を両方学習。観測も学習する。144だけ更新する旧halfの説明を流用しない|
|PDF46–47、式3.6|条件付きの候補提案|継承logit＋残差＋固定prior、合法pool、Gumbel/PL試行prefix、AmountのCategorical/条件付きNormal、独立epsilonコインを記載。温度/標準偏差/減衰はSUBMISSION_READMEの実値へ|
|PDF47–49、式3.7–3.13、図3.9/3.10|符号量/幾何proxy入力、Scorer、max2/Keepの採択|SOPA payloadと必要sideの物理合算を明記。SR/入力自身から作るproxyを実測GT D1/D2と区別。Scorerは固定ではなくBD反実仮想教師で更新。幅1.75未満で後段候補を生成しない規則と固定priorを隠さない|
|PDF49–52、3.4、式3.14–3.17、Algorithm1|非微分Codecから学習する動機|旧Route8の逐次3回PG/温度2/Adam/clip5/Entropy主損失を置換。9点の実測BD、量子化条件別の反実仮想信用、追加Actorの採択条件付き平均、固定初期方策KL、3 AdamW/WD0/module clip1へ統一。単点J/圧縮・幾何成分は診断であり主目的へ戻していない|
|PDF52、推論|GT教師で事後選択しない説明|任意PLYのpure inference入口、入力自身の幾何/SOPA/SR使用、edited_integer.plyの座標を明記。外部正解Plan/教師法線は不要。新規形状への汎化性能は未実証部分がある|
|PDF54–55、表4.1/4.2|AE0/SR2/9幅|実際の実行環境を前処理/Codecの2環境へ分ける。32曲線推奨と、既に実施した8/16曲線を混同しない。学習率、seed247、Validation8、最大508102/644062を実値で記載|
|PDF56–62、第4章、表4.4–4.8|RD比較・編集統計の構成|既存表のRoute8 0/30/54/78更新、FineAdd66/70、Teacher RDOをReport44と称さない。Report44結果は保存revision・各曲線Checkpoint・全9点CSV・Akima/PCHIP付きで別表として掲載する。8→16の悪化、系列別悪化、固定対照、CPU/hybridの区別を含める|
|PDF63–64、第5章|研究目的|旧Amount共有20Episode/2000Stepの結論を今回の実証範囲へ修正。現時点はCPU・1seed・開発4での小改善、−5%/長期性能/未知系列汎化は未達または未確認とする|
|PDF34–39、関連研究、PDF66–68文献|Codec/VVNの説明枠|VVNも局所/Subtree編集をする。surrogateはG-PCC。AE0ではSLNEを利用していない。SOPAをダウンサンプリングそのものと書かない。書誌・引用・権利・大学手続きはCSVの個別番号に従い著者が対応|

学習信号の記載は `full_credit.py` / `full_objective.py` / `full_observer.py` / `full_point.py` / `full_run.py` を正とする。提出入口の `formal_runtime.py` は主目的と補助の勾配を別々に監査するだけで、損失やOptimizer更新式を増やさない。

観測Add/AdjustはPruneとの競合条件になる潜在行動であり、現在の観測Planへ直接渡すのはPrune。基本編集側のAdd等とは区別する。全Add/Adjust Planを直接継承するNetworkと説明しない。

## まだ科学的に主張できない事項

- 三Networkの全モジュールが、各々の単独寄与によって汎化BDを改善したという因果的主張。共同更新・総体の8曲線平均改善と、各部分のアブレーションは異なる。
- 高epsilonが長期的に劣る/優れるという一般結論。8曲線・1seedの優先配分判断に留める。
- 16曲線への延長で単調に改善したという主張。16は8を上回らない。
- 開発4を完全独立Test/未知系列と呼ぶこと。祖先モデルの全学習履歴は未確認。
- 完全な第三者再現、全資産の配布権利、全97件完全解決。No.74等の資産配置依存も残っている。
