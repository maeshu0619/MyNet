# Route11　未編集点群からの統合Voxel編集

標準Route10は凍結Route9の編集結果から移送先を学習します。Route11は量子化・重複整理済みの未編集点群から始まり、Actorが合法な削減、分散削減、N0/N1調整、Add、局所Prune、Merge・Restoreを組み合わせます。各段の整数集合はPlanを組むための仮編集です。最終符号化には採択したPlanだけを使います。

分散削減は相対編集割合と16～256セル、上位親削減はX2～X7を対象にします。Countは存続X2を保持し、N0とN1を独立に調整します。`--joint` は構造編集とCountを一つの条件付き行動として探索する対照です。過去の座標差分、Route9の重み、TeacherのRD順位を推論に入力しません。

既定では占有・SOPA観測・被覆の軽量特徴で採点し、サンプルした候補一件へActual符号化・復号とMPEG評価を行います。方策勾配でActorと採点器の両方を更新します。`--measure-all` は最大二候補を実測して採点器の期待RDを計算する対照です。`--preview exact` は採点にSOPA確定物理長と直接SRを使う対照です。Actual品質はOriginal GTと実復号点群で測ります。学習には物理総bitsの対数比と、D1/D2の同品質換算レート差の悪い方を用います。

## 短期試験と再開

```bash
cd /home/maejima/MasterEx/myNet
conda activate myOA

python -B train.py --test_route 11 \
  --episodes 2 --steps-per-episode 8 --schedule-steps 128 \
  --joint --train-widths 2.25 3 4 --budget 16

# 起動時の Route11 logs= のディレクトリ
RUN=/data/maejima/log/YYYYMMDD/MyNetwork_train/SparsePCGC/実行フォルダ名
python -B train.py --test_route 11 --resume --run-root "$RUN" --episodes 4 --budget 32
python -B train.py --test_route 11 --mode plot --run-root "$RUN"
```

Episode数とActual予算は通算値です。再開時はモデル、Optimizer、乱数、探索日程、経験を復元します。日付別実行フォルダ内に端末と同じtxt、Step／Episode CSV、縦並びのPNGを保存します。`--validate-every 1` を新規開始時に指定すると、毎Episode終了時に内部8i longdress・MVUB sarahの全9点を評価し、両軸の非劣化で `best_internal.pth` を更新します。このCheckpointはRoute10正式モデルの置換には使いません。

## 全9点評価と任意PLYの推論

```bash
EVAL=$(mktemp -d)
cp "$RUN/config.json" "$EVAL/config.json"
python -B train.py --test_route 11 --mode evaluate --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --group internal --series longdress sarah \
  --output "$EVAL/rd" --reuse-run "$RUN" --budget 18

INPUT=/path/to/cloud.ply
python -B train.py --test_route 11 --mode infer --run-root "$EVAL" \
  --checkpoint "$RUN/latest.pth" --input-ply "$INPUT" --width 3 \
  --output "$EVAL/codec" --budget 19
```

正式比較は `--group fixed` と `--group development` に対して別々に `--output` を指定します。AkimaとPCHIPのフレーム別結果を保存し、非単調曲線は厳格平均から区別します。幅の細かい点を含む新規Actual測定やGPU待機は所要時間に上乗せされます。

研究対照の `--occupancy-context` は、入力のX0/X1およびX1/X2の充填率を学習に追加します。 `--bootstrap-bank` はRoute11が訓練用点群で事前にActual測定した候補を受け取り、 `--near-search .7` は成功Planの近傍を訓練時に混合します。長期訓練の採用判断には未学習点群での検証が必要です。

`--pareto-scorer` は実測D1/D2の同品質対数レート差を別々に推定し、Keepを基準に、予測RDの悪い方で採点します。候補選択用の予測と実測RD損失は別に記録します。

標準Route10の再現設定は既存の [Route10 README](../route10/README.md) にあります。
