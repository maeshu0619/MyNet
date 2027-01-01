# MyNet / Route12 提出用共同学習

提出対象は **Report44の実測9点BD共同学習**です。観測・基本編集・追加編集の最大508,102要素を学習し、SparsePCGCは固定します。学習の成立と、長期訓練での性能達成は区別します。

- [正式な実行・再開・評価・推論手順](reports/report44_route12_exploration/SUBMISSION_README.md)
- [Report44：比較結果・限界・提出判定](reports/report44_route12_exploration/Report44.md)
- [教授の全97件への対応表](reports/report44_route12_exploration/02_issue_plan.csv)
- [旧Report43の実行経路](experiments/route12/FULL_BD_README.md)
- [旧Route12 BD経路](experiments/route12/BD_FORMAL_README.md)

False、Route10、Route12の従来経路・重み・ログは保存しています。古いRunは対応する保存ソースで実行してください。ソース・設定・Codecの不一致を無視して再開しません。

現在の実行環境は研究室サーバの2つのPython環境と外部資産を利用します。チェックポイント、データ、外部ソフトウェアの配布権利を一律に保証するものではありません。[依存関係・権利・再現性の残存事項](reports/report44_route12_exploration/DEPENDENCIES.md)を確認してください。新しいライセンスを第三者資産へ適用していません。

## Report46の追加検証

[Report46：最終比較とNO-GO判定](reports/report46_route12_final/Report46.md)で、同じ508,102要素による4改良方式と固定対照、各8曲線を比較しました。新方式はいずれも探索なし開発BDの改善に至らず、正式な長期訓練は保留です。[実装済みCLIと検証範囲](reports/report46_route12_final/FINAL_COMMANDS.md)を参照してください。既存bestは比較専用として保護しています。初期モデルは過去Route10の16更新と42.pthを継承しており、ゼロからの学習と説明しません。
