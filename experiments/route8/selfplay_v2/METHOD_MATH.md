# Route8 v2の学習式と評価式

入力GTから求めた整数占有構造、現在のNative SR活性座標・classifier出力、Voxel Sizeを観測する。
Actorは旧自己探索MLPと零初期化の32→48射影からなる。総10,465パラメータ、学習対象10,369。
Native Encoder/SR、42.pthは凍結する。位置は合法な疎候補から選び、Countの細部座標は既存の合法realizerが実現する。

Count入力単位の対照Eでは、訓練Root候補だけから一次・二次比率特徴のRMSを求める。
教師の候補順位・RD値、Validation、Testは校正に使わない。

\[
u_j=\sqrt{K^{-1}\sum_{k=1}^K a_{k,j}^2},\quad
\widetilde a_j=a_j/u_j,\quad
\widetilde W_a=W_a\operatorname{diag}(u).
\]

最初の8比率特徴だけを校正し、3個の種類指標は単位1を維持する。
初期の線形計算は数学的に同一であり、実入力でfloat32のForward/確率差を検算してから学習する。
Adamの最適化座標は変わるため、異なる単位の重み・勾配L2だけを改善根拠にしない。
単位はcheckpointのconfigに保存し、専用restoreが再現する。旧checkpointは単位1のまま扱う。

```mermaid
flowchart LR
 GT[Original GTと量子化条件] --> OBS[凍結42 PruneとNative観測]
 OBS --> ACT[学習可能な共同Actor]
 ACT --> ROOT[Root Count・GT・Stop]
 ROOT --> FOLLOW[局所Add・Prune・Swap・Count・Stop]
 FOLLOW --> X0[合法整数X0]
 X0 --> CODEC[Native実符号化・SR復号]
 CODEC --> RD[Original GT基準MPEG D1/D2と物理bits]
 RD --> PG[正確なscore-function更新]
 PG --> ACT
```

## 分布と探索正則化

温度を (T)、一様混合率を (epsilon)、Family内候補数を (N_f) とする。

\[
z_a=s_\theta(s,a)/T,\quad
u_f=\operatorname{logsumexp}_{a\in f}z_a-\log N_f,
\]
\[
p_f=(1-\epsilon)\operatorname{softmax}(u)_f+\epsilon/F,
\quad q_{a|f}=(1-\epsilon)\operatorname{softmax}(z_f)_a+\epsilon/N_f.
\]
\[
\pi_\theta(f,a|s)=p_fq_{a|f},\quad
\rho(f,a|s)=1/(FN_f),\quad
L_{KL}=\beta D_{KL}(\pi_\theta\Vert\rho).
\]

旧方式の (H(F)+\sum_f p_f H(A|f)) と異なり、Family内が一様なだけでは
候補数 (log N_f) に比例した探索bonusを与えない。実際の混合分布からsampleし、そのlog probabilityを使用する。
KLは訪問状態での局所正則化として微分する。将来のKLへの到達確率も含む完全な累積正則化勾配とは主張しない。

推論規則はFamily別greedy、共同確率最大、事前分布補正 (argmax_a\log(\pi_a/\rho_a)) をValidationで比較する。
それぞれ異なる規則であり、最後の規則を共同確率最大とは呼ばない。
追加対照としてRootは階層greedy、後続は共同確率最大とする段階別規則もValidationで検証する。
候補数の異なるRoot Count群と具体編集を区別する推論対照であり、行動Familyの禁止や割合固定は行わない。

## Actual報酬

\[
L_{com}(v)=100(B_{edited}(v)/B_{GT}(v)-1),
\]
\[
\Delta_m=\log\{B_{edited}/B_{GT,m}(q_m)\},\qquad
R=-\max(\Delta_{D1},\Delta_{D2}).
\]

(B) はsideを含む物理総bits、(q_m) はOriginal GT基準の実復号MPEG PSNR。
補間は訓練GT全9点のlog-rate PCHIPとし、外挿しない。
支持範囲外は、最寄り端点のrate比と品質差/spanの明示ペナルティであり、同品質RD改善値とは区別する。
過去の同一入力のActual cacheは関数評価の再利用であり、過去行動をon-policyとして更新する処理ではない。

## 共有Rootと比較型credit

Root (h) を1回sampleし、同じRoot後状態から独立継続 (omega_1,omega_2) をsampleする。
完成報酬を (R_i)、当該行動前の実測prefix報酬を (r_{i,t}) とする。
他方の同じ残り深度の残差を (z_{j,t}=R_j-r_{j,t}) とし、他方が既にStopなら0とする。

\[
\hat g_{root}=\frac{R_1+R_2}{2}\nabla_\theta\log\pi_\theta(h|s_0),
\]
\[
\hat g_{follow}=\frac12\sum_{i=1}^2\sum_t
\left[(R_i-r_{i,t})-z_{3-i,t}\right]
\nabla_\theta\log\pi_\theta(a_{i,t}|s_{i,t}).
\]

prefixと他方残差はいずれも当該行動に依存しないbaseline。
Rootを差分returnだけで更新してはいけない。Actual/離散操作には通常の微分を仮定しない。
最小化するActor項は上のscore-function項の符号を反転したものにKLを加える。
共有Rootと2段階継続を全列挙した離散テストで、期待勾配の一致を検証している。

## 正式BD-rate

\[
BD_m=100\left[\exp\left\{\frac{\ln 10}{q_H-q_L}
\int_{q_L}^{q_H}\left(\log_{10}B_{MINE,m}(q)-\log_{10}B_{GT,m}(q)\right)dq\right\}-1\right].
\]

全9点と共通PSNR区間を使用し、Akima主、PCHIP補助とする。
bits/bppの分母はGT/MINEとも元GT点数。PSNRの事後丸め・RD点除外はしない。
非単調曲線のraw積分は診断値であり、正式平均へ混ぜない。有効フレーム数を併記する。
