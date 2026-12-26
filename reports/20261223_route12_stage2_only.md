# Route12 第2段単独の実装と候補空間の診断

Route12に案Aの一段階処理を実装した。未編集の整数点群を起点に、旧Route10の第2段の19次元特徴・条件付きActor・採点器を使う。候補は入力の多重解像度構造から組み立て、採択した完成Planを一度適用する。候補を仮に適用する処理は合法性・プレビューに用いる。仮編集からの第二回候補生成は行わない。第1段のモデルは構築・Forwardしていない。

旧Route10の16更新Checkpoint d377bad9e3f79b8dcec39e0c9be826195a76e2a94d5a9681f718e346beb91232からActorと採点器の重みを厳密に移植した。両者は学習対象。学習用の実装は実測RD差の方策勾配と二軸回帰・順位補助を既存Route10から利用する。旧第1段の学習済みパラメータはRoute12のNetworkに含めていない。

訓練分割の8i loot・MVUB david、各9量子化点で、各4件、2構成計144候補をCPUで生成した。全候補で整数集合の重複がなく、N0/N1が保存されることを検査した。

| 案Aの対照 | 候補 | Merge | Restore |
|---|---:|---:|---:|
| 旧第2段の候補生成 | 72 | 72 | 0 |
| 近傍表面に支持された空きX2を許可 | 72 | 22 | 50 |

旧候補生成には、Restore先の空きX2が元Rootにも占有されていることを要求する条件があった。未編集点群をRootとして与えると、現在空きでRootには存在するセルがなく、この経路のRestore候補が消失する。Route12の拡張対照は、空きセル中心から元入力への距離が3格子単位以内のセルを候補に含める。これはActualの有効性が確認済みの規則ではなく、候補空間の欠落を解消する仮説。

両構成のAmountは1・2・4領域で、移送はN0/N1を維持する。旧第1段のCountが変更していたSR点数はこの行動空間では変更できない。例としてlootの幅3.0は、未編集N0/N1が98694/25325、第1段後は94434/21657だった。第2段単独の空間はこの点数変更を表現できない。この制約が性能上の障害になるかは実測が必要で、第1段が必要不可欠だという結論には至っていない。

既存の比較基準は固定Validation D1 −3.431876%／D2 −4.069209%、開発 −3.536262%／−4.406932%。旧Route10の保存済み再現結果は前回の検証を参照する。今回のRoute12のBD-rateは未測定。

Actual評価を開始したところ、実行中のRoute11長期訓練（PID 3777646、開始から約9時間）がNative GPUロックを保持していた。Route12の待機プロセスだけを中断した。既存訓練を停止・変更せず、CPU検査を実施した。CPUバックエンドへ条件を変えて既存hybrid測定値と直接比較することも行っていない。

したがって、案AのActual、4条件の9点比較、事後最良とNetwork選択の比較、短期Actual学習、保存再開、Route10・11との同条件速度比較は未完了。案Aの不足を実測で判断できないため、案B・Cへは進めていない。性能最良モデルの採用は行っていない。

次の実測では同じloot・davidの各9点について、既存未編集・第1段のみ・旧Route10全体を比較原点とし、Route12の元の候補空間と拡張候補空間を同一予算で測る。Mergeによる符号量削減だけで旧性能を再現できるかを先に調べる。改善が不足すれば、同じ実X0編集予算でAmountの拡張と分散配置を比較する。その後にCount能力の追加を検討する。現段階で案Aを採用済み、旧性能を再現済み、訓練コマンドをActual動作確認済みとは扱えない。

実装は [run.py](/home/maejima/MasterEx/myNet/experiments/route12/run.py)、[data.py](/home/maejima/MasterEx/myNet/experiments/route12/data.py)、[proposal.py](/home/maejima/MasterEx/myNet/experiments/route12/proposal.py)、[expanded.py](/home/maejima/MasterEx/myNet/experiments/route12/expanded.py)。train.pyへRoute12だけを識別する早期分岐を追加した。既存Route10・11とCodecのファイルは今回変更していない。

[元候補の全72件](/data/maejima/log/independent_experiments/route12_20261223.3KxgVX/inspection/inspection.json)・[拡張候補の全72件](/data/maejima/log/independent_experiments/route12_20261223.3KxgVX/expanded_inspection/inspection.json)・[重みの保護ハッシュ](/data/maejima/log/independent_experiments/route12_20261223.3KxgVX/protected.sha256)・[実行手順と未検証項目](/home/maejima/MasterEx/myNet/experiments/route12/README.md)
