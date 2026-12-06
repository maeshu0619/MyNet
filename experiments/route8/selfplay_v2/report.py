"""生の訓練値と正式/診断RDを分離し、論文用の表と図を保存する。"""
import hashlib
import json
import os
from pathlib import Path
import time
import numpy as np
import pandas as pd
from utils.bdrate.io import save_json, sha256, read_vertices
from experiments.route8.rd import matched
from experiments.route8.selfplay_v2.io import replace_json


def formal_summary(items):
    groups = {}
    for r in items:
        groups.setdefault((r['scope'], r['dataset'], r['method'], r['metric'], r['interpolator']), []).append(r)
    result = []
    for k, rows in groups.items():
        valid = [r for r in rows if r['strict_valid']]
        result.append(dict(scope=k[0], dataset=k[1], method=k[2], metric=k[3], interpolator=k[4],
            formal_BD_percent=float(np.mean([r['BD_percent'] for r in valid])) if valid else None,
            valid_frames=len(valid), total_frames=len(rows), invalid_frames=len(rows)-len(valid),
            raw_diagnostic_mean=float(np.mean([r['BD_percent'] for r in rows])) if all(r['BD_percent'] is not None for r in rows) else None,
            diagnostic_is_not_formal=not all(r['strict_valid'] for r in rows)))
    return result


def decoder_check(root, cases):
    path = root/'report/decoder_checks.json'
    if path.exists():
        return json.loads(path.read_text())
    from experiments.route8.recovery import ResumableWorker
    worker = ResumableWorker(root/('decoder_worker_'+str(time.time_ns())))
    rows = [];seen = set()
    try:
        for d in cases:
            ds = d['entry']['dataset']
            if ds in seen:
                continue
            seen.add(ds);row = d['methods']['V2_Network'][4];a = row['actual']
            out = worker.request('profile', root/'report/decoder'/ds, main=a['streams'][0], side=a['streams'][1])
            left = np.unique(read_vertices(a['decoded_path'])[0], axis=0)
            right = np.unique(read_vertices(out['decoded_path'])[0], axis=0)
            if not np.array_equal(left, right):
                raise RuntimeError('独立Decoderの復号集合が不一致')
            rows.append(dict(dataset=ds, exact_decoded_set=True, GT_required=False, Network_required=False,
                bits=8*sum(Path(p).stat().st_size for p in a['streams']), seconds=out['seconds']))
    finally:
        worker.close()
    save_json(path, rows);return rows


def report(root):
    root = Path(root);out = root/'report';out.mkdir(exist_ok=True)
    os.environ.setdefault('MPLCONFIGDIR', str(root/'tmp/matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    protocol = json.loads((root/'protocol.json').read_text())
    split_rows = [dict(split=split, source=r['entry']['source'], sha256=r['entry']['source_sha256'],
        dataset=r['entry']['dataset'], sequence=r['entry']['sequence'], points=r['entry']['points'],
        voxels=json.dumps(r['entry']['voxels']), origin=json.dumps(r['entry']['origin']), peak=r['entry']['peak'])
        for split in ('train', 'validation', 'test') for r in protocol[split]]
    metrics, actions, bd, rd, comparisons, cases, boundary, integrals = [], [], [], [], [], [], [], []
    for p in (root/'boundary_probe').glob('*/ratio_*.json'):
        r = json.loads(p.read_text())
        boundary.append(dict(source=r['source'], voxel=r['voxel'], ratio1=r['action']['ratio1'], bits=r['bits'],
            d1_psnr=r['d1_psnr'], d2_psnr=r['d2_psnr'], reward=r['reward'], invalid=r['invalid'],
            diagnostic_not_network_performance=True))
    for p in sorted((root/'training').glob('*/history.jsonl')):
        for line in p.read_text().splitlines():
            d = json.loads(line);m = dict(run=p.parent.name, **d['metric']);m['config'] = json.dumps(m['config']);metrics.append(m)
            for replica, roll in enumerate(d.get('replicated_rollouts', [d['rollout']])):
                for branch, b in enumerate(roll['branches']):
                    for a in ([roll['root']] if branch == 0 else [])+b['actions']:
                        actions.append(dict(run=p.parent.name, update=m['update'], replica=replica,
                            branch=-1 if a['phase'] == 0 else branch, dataset=roll['dataset'],
                            source=roll['source'], voxel=roll['voxel'], phase=a['phase'], family=a['action']['family'],
                            reward_before=a['reward_before'], reward_after=a['reward_after'],
                            immediate_gain=a['reward_after']-a['reward_before'],
                            terminal_reward=float(np.mean([z['reward'] for z in roll['branches']])) if a['phase'] == 0 else b['reward'],
                            probability=a['probability'], KL=a['KL'], bits=a['bits'],
                            Actual_compression_percent=a['Actual_compression_percent'], d1_psnr=a['d1_psnr'], d2_psnr=a['d2_psnr'],
                            outside_support=a['reward']['outside_support'], invalid=a['invalid'],
                            Add=a['operations'].get('Add', 0), Prune=a['operations'].get('Prune', 0),
                            merged=len(a.get('verified_equivalents', []))))
    collections = [(p.parent.name, p) for p in (root/'evaluations').glob('*/summary.json')]
    for scope, _ in collections:
        for p in (root/'evaluations'/scope).glob('*/completed.json'):
            d = json.loads(p.read_text())
            if not d['BD']:
                continue
            if scope == 'test':
                cases.append(d)
            _collect(d, scope, bd, rd, comparisons, integrals)
    for p in (root/'controls').glob('*/completed.json'):
        _collect(json.loads(p.read_text()), 'controls_test', bd, rd, comparisons, integrals)
    # 同じValidationの既存Teacher測定は読み取り専用で比較表へ追加する。
    for record in protocol['validation']:
        path = Path(record['folder'])/'teacher.json'
        if path.exists():
            t = json.loads(path.read_text());e = record['entry']
            if t.get('source', e['source']) != e['source']:
                raise ValueError('Validation Teacherの入力が異なる')
            base = [dict(r, bpp=r['bits']/e['points']) for r in t['baseline']]
            methods = {name: [dict(r, bpp=r['bits']/e['points']) for r in rows]
                       for name, rows in [('Prune100', t['Prune100']), ('Teacher', t['mine'])]}
            from experiments.route8.rd import curves
            d = dict(entry=e, baseline=base, methods=methods, BD={name: curves(base, rows) for name, rows in methods.items()})
            _collect(d, 'validation_controls_cached', bd, rd, comparisons, integrals)
    formal = formal_summary(bd)
    tables = dict(Training=metrics, Actions=actions, BD_per_frame=bd, Formal_BD=formal, RD_points=rd,
        Root_follow=comparisons, Boundary_probe=boundary, Independent_integral=integrals, Splits=split_rows)
    if (root/'feature_benchmark.json').exists():
        benchmark = json.loads((root/'feature_benchmark.json').read_text())
        tables['Feature_benchmark'] = benchmark['feature_times']
    if comparisons:
        from collections import Counter
        counts = Counter((r['scope'], r['dataset'], family) for r in comparisons
                         for family in r['families'].split(',') if family)
        tables['Follow_distribution'] = [dict(scope=k[0], dataset=k[1], family=k[2], count=n)
                                         for k, n in sorted(counts.items())]
    for sheet, rows in tables.items():
        pd.DataFrame(rows).to_csv(out/(sheet+'.csv'), index=False)
    with pd.ExcelWriter(out/'results.xlsx', engine='openpyxl') as writer:
        for sheet, rows in tables.items():
            pd.DataFrame(rows).to_excel(writer, sheet_name=sheet, index=False)
    if metrics:
        f = pd.DataFrame(metrics);fig, axes = plt.subplots(2, 3, figsize=(13, 7))
        for ax, col in zip(axes.flat, ['Actor_loss', 'reward', 'Actual_compression_percent', 'PG_gradient_l2', 'KL_gradient_l2', 'parameter_update_l2']):
            for name, group in f.groupby('run'):
                ax.plot(group['update'], group[col], label=name, alpha=.8)
            ax.set_title(col);ax.grid(alpha=.2)
        axes.flat[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/'learning_raw.png', dpi=160);plt.close(fig)
    frame = pd.DataFrame(rd)
    if len(frame):
        for (scope, cloud), f in frame[frame.scope.isin(['test', 'seed_test', 'controls_test', 'old_self_test'])].groupby(['scope', 'cloud']):
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, m in zip(axes, ['d1_psnr', 'd2_psnr']):
                for name, group in f.groupby('method'):
                    q = group.sort_values(m);ax.plot(q[m], q['bpp'], '.-', label=name)
                ax.set_xlabel(m+' [dB]');ax.set_ylabel('bits / Original GT point');ax.grid(alpha=.2)
            axes[0].legend(fontsize=7);fig.tight_layout();fig.savefig(out/(scope+'_'+cloud+'.png'), dpi=140);plt.close(fig)
        # 同一Testの旧方式と新方式を一枚で比較。全九点を維持する。
        test_scopes = ['test', 'seed_test', 'controls_test', 'old_self_test']
        for cloud, f in frame[frame.scope.isin(test_scopes)].groupby('cloud'):
            fig, axes = plt.subplots(1, 2, figsize=(12, 4.5));shown_gt = False
            for (scope, method), group in f.groupby(['scope', 'method']):
                if method == 'GT':
                    if shown_gt:
                        continue
                    shown_gt = True;label = 'GT'
                else:
                    label = scope+':'+method
                for ax, m in zip(axes, ['d1_psnr', 'd2_psnr']):
                    q = group.sort_values(m);ax.plot(q[m], q['bpp'], '.-', label=label, markersize=4)
            for ax, m in zip(axes, ['D1 PSNR [dB]', 'D2 PSNR [dB]']):
                ax.set_xlabel(m);ax.set_ylabel('bits / Original GT point');ax.grid(alpha=.2)
            axes[0].legend(fontsize=6);fig.suptitle(cloud);fig.tight_layout()
            fig.savefig(out/('comparison_'+cloud+'.png'), dpi=180)
            fig.savefig(out/('comparison_'+cloud+'.pdf'));plt.close(fig)
    checks = decoder_check(root, cases) if cases else []
    # 旧成果物の保護を確認。入口の既定mode変更だけは依頼された分岐変更。
    old = Path(protocol['reuse'][0]);changed = []
    for p, expected in json.loads((old/'protected.json').read_text()).items():
        if str(p) == 'models/route8/entry.py':
            continue
        if sha256(p) != expected:
            changed.append(p)
    if changed:
        raise RuntimeError('保護対象の変更: '+str(changed[:5]))
    frozen = json.loads((root/'frozen.json').read_text()) if (root/'frozen.json').exists() else None
    if frozen:
        for p, h in frozen['sha256'].items():
            if sha256(p) != h:
                raise RuntimeError('Test凍結後の変更: '+p)
    primary = [r for r in formal if r['scope'] == 'test' and r['dataset'] == '8i' and r['method'] == 'V2_Network' and r['interpolator'] == 'akima']
    goal = len(primary) == 2 and all(r['valid_frames'] == r['total_frames'] and r['formal_BD_percent'] <= -5 for r in primary)
    replace_json(out/'audit.json', dict(protected_changed=changed, decoder_checks=checks, both_minus5=goal,
        all_nine_points_retained=True, Test_retuning=False, independent_Test_limitations=protocol['independence']))
    text = paper_text(root, protocol, formal, metrics, actions, goal)+'\n'+Path('experiments/route8/selfplay_v2/METHOD_MATH.md').read_text()
    (out/'PAPER_READY.md').write_text(text)
    print(text, flush=True)


def _collect(d, scope, bd, rd, comparisons, integrals):
    e = d['entry'];cloud = Path(e['source']).stem
    for method, values in d['BD'].items():
        for metric, methods in values.items():
            for interpolator, b in methods.items():
                bd.append(dict(scope=scope, dataset=e['dataset'], cloud=cloud, method=method, metric=metric,
                    interpolator=interpolator, BD_percent=b.get('bd_rate_percent'),
                    strict_valid=b['status'] == 'ok' and b.get('strict_status', 'ok') == 'ok',
                    strict_status=b.get('strict_status', b['status']), q_low=b.get('psnr_low'), q_high=b.get('psnr_high')))
                if b.get('bd_rate_percent') is not None:
                    # 保存された値を別の数値積分で照合。正式/診断の区別は変えない。
                    from scipy.interpolate import PchipInterpolator, Akima1DInterpolator
                    from scipy.integrate import quad
                    def spline(rows):
                        q = np.asarray([r[metric+'_psnr'] for r in rows]);order = np.argsort(q)
                        q = q[order];rate = np.log10([r['bits'] for r in rows])[order]
                        f = {'akima': Akima1DInterpolator, 'pchip': PchipInterpolator}[interpolator](q, rate)
                        f.extrapolate = False
                        return q, f
                    x, a = spline(d['baseline']);y, c = spline(d['methods'][method])
                    lo, hi = max(x[0], y[0]), min(x[-1], y[-1])
                    knots = sorted(set(float(v) for v in np.r_[x, y] if lo < v < hi))
                    integral = quad(lambda q: float(c(q)-a(q)), lo, hi, points=knots, epsabs=1e-10, limit=128)[0]
                    value = float(100*np.expm1(integral/(hi-lo)*np.log(10)))
                    error = abs(value-b['bd_rate_percent'])
                    if error > 1e-6:
                        raise RuntimeError('独立BD積分が一致しない: '+str((scope, cloud, method, metric, error)))
                    integrals.append(dict(scope=scope, cloud=cloud, method=method, metric=metric,
                        interpolator=interpolator, recomputed_percent=value, absolute_error_percent=error))
    all_methods = {'GT': d['baseline']}
    all_methods.update(d['methods'])
    for method, rows in all_methods.items():
        for r in rows:
            if 'bpp' in r and not np.isclose(r['bpp'], r['bits']/e['points'], rtol=1e-12, atol=1e-14):
                raise RuntimeError('Original GT点数によるbppと不一致')
            if 'actual' in r:
                physical = 8*sum(Path(p).stat().st_size for p in r['actual']['streams'])
                if physical != r['bits']:
                    raise RuntimeError('物理stream bitsが結果表と不一致')
            base = next(z for z in d['baseline'] if z['voxel_size'] == r['voxel_size'])
            same = {m: matched(d['baseline'], r, m) for m in ('d1', 'd2')}
            rd.append(dict(scope=scope, dataset=e['dataset'], cloud=cloud, method=method, voxel=r['voxel_size'],
                bits=r['bits'], bpp=r['bits']/e['points'], d1_psnr=r['d1_psnr'], d2_psnr=r['d2_psnr'],
                Actual_compression_percent=100*(r['bits']/base['bits']-1),
                d1_change=r['d1_psnr']-base['d1_psnr'], d2_change=r['d2_psnr']-base['d2_psnr'],
                same_quality_d1_percent=same['d1']['rate_percent'], same_quality_d2_percent=same['d2']['rate_percent'],
                same_quality_d1_status=same['d1']['status'], same_quality_d2_status=same['d2']['status']))
    for r in d.get('rollouts', []):
        if 'branches' not in r:
            continue
        b = r['branches'][0]
        comparisons.append(dict(scope=scope, dataset=e['dataset'], cloud=cloud, voxel=r['voxel'],
            root_reward=r['root']['reward_after'], final_reward=b['reward'],
            follow_gain=b['reward']-r['root']['reward_after'],
            families=','.join(a['action']['family'] for a in b['actions'])))


def paper_text(root, protocol, formal, metrics, actions, goal):
    selection_path = root/'final_selection.json' if (root/'final_selection.json').exists() else root/'trained_selection.json'
    selection = json.loads(selection_path.read_text()) if selection_path.exists() else {}
    rows = [r for r in formal if r['scope'] in ('test', 'seed_test', 'old_self_test', 'controls_test') and r['interpolator'] == 'akima']
    table = '\n'.join('|{scope}|{dataset}|{method}|{metric}|{value}|{valid_frames}/{total_frames}|'.format(
        value='invalid' if r['formal_BD_percent'] is None else '%.6f%%' % r['formal_BD_percent'], **r) for r in rows)
    train = pd.DataFrame(metrics)
    timing = train.seconds.sum() if len(train) else 0.
    training_table = '\n'.join('|%s|%d|%.6f|%.6f|%.1f%%|' %
        (name, len(g), g.Actual_compression_percent.mean(), g.reward.mean(), 100*g.clipped.mean())
        for name, g in train.groupby('run')) if len(train) else ''
    selected_scope = Path(selection.get('best', {}).get('selection_validation',
        selection.get('best', {}).get('validation', 'missing/summary.json'))).parent.name
    validation_rows = [r for r in formal if r['scope'] in
        ('initial_hierarchical', 'validation_controls_cached', selected_scope) and r['interpolator'] == 'akima']
    validation_table = '\n'.join('|{scope}|{dataset}|{method}|{metric}|{value}|{valid_frames}/{total_frames}|'.format(
        value='invalid' if r['formal_BD_percent'] is None else '%.6f%%' % r['formal_BD_percent'], **r)
        for r in validation_rows)
    rp = next((root/name for name in ('regression_latest.json', 'regression_final.json', 'regression.json')
               if (root/name).exists()), root/'regression.json')
    regression = json.loads(rp.read_text()) if rp.exists() else None
    ablation = json.loads((root/'ablation_selection.json').read_text()) if (root/'ablation_selection.json').exists() else None
    diagnostics = {name: json.loads((root/name).read_text()) for name in
        ('cache_collision_audit/audit.json', 'D_trial_done.json', 'D_full_confirmation.json',
         'mixed_decoding_trial.json', 'E_initial_match.json', 'E_units_done.json') if (root/name).exists()}
    diagnostic_brief = {name: {k: v for k, v in d.items() if k in
        ('criterion', 'adopted', 'reason', 'old_stream_self_consistent', 'saved_bits',
         'fresh_encode_same_bits', 'fresh_encode_same_set')} for name, d in diagnostics.items()}
    best = selection.get('best', {})
    ablation_table = '\n'.join('|%s|%s|%s|%d|%d|%.6f|%s|' %
        (r['name'], r['config']['features'], '2継続' if r['config']['paired'] else '1 Plan',
         r['updates'], r['new_encodes'], r['diagnostic']['mean_reward'],
         '未評価' if 'nine_point_criterion' not in r else '%.6f%%' % r['nine_point_criterion'])
        for r in (ablation or {}).get('outcomes', []))
    return f'''# Route8 v2：自己探索型SparsePCGC前処理

## 性能判定
独立8i Test全4フレーム・全9点でD1/D2とも−5%以下：**{'達成' if goal else '未達'}**。
未達、strict-invalid、初期モデル未満を成功として扱わない。
選定元checkpoint：`{best.get('checkpoint', '未選定')}`、更新数：{best.get('updates', '未確定')}。
採用推論規則：`{selection.get('mode', '未確定')}`、採用特徴：`{best.get('config', {}).get('features', '未確定')}`。
Count入力単位校正の採用：`{bool(best.get('config', {}).get('action_units'))}`。
選定詳細と初期超えの判定は`{selection_path}`。Test結果による再選定は行わない。

## 手法
凍結42.pthのPrune出力とNative構造観測から、旧自己探索Actorを初期値とする単一Policyが
Count・Stop・具体X2 Add/Prune/Swap・細部Add/Pruneを選ぶ。Adjustなし。
既存MLPに零初期化の32→48疎観測射影を追加。A=既存特徴、B=A+活性座標/SR統計。
C=B+現在のNative活性点と入力GT占有の被覆・局所密度・親占有。
D案はCのCount候補について、被覆統計とN0/N1相対変更量の交差特徴を同じ32次元へ入力する対照である。
追加の学習モジュールやパラメータは増やさず、全9点Validation済み候補だけを最終選定へ含める。
E案は訓練Root候補の最初の8個の一次・二次比率特徴を実測RMS単位へ変換する。
同時に最初の線形層の対応重みを逆変換し、初期Forwardを保持してから同じActual方策学習を行う。
Teacher順位ラベル・Validation・Testで入力単位を校正しない。action_unit_calibration.jsonとE_initial_match.jsonを参照。
単位変換はAdamの最適化座標を変更するため、異なる設定のパラメータL2・勾配L2だけで優劣を判断しない。
採否はActualの全9点Validationで決定する。正則化・報酬・学習率の倍率変更ではない。
候補別のMPEG品質は計算せず、現在のclassifier確率順位帯とGT占有の対応だけを観測する。
局所親子差分は既存41次元に保持する。Nativeの隠れ埋め込み全体を入力した方式ではない。
教師最良行動のCE/KL蒸留は実施しない。ここでのKLは探索事前分布への正則化である。
Family数F、候補数N_fに対してrho(f,a)=1/(F N_f)、正則化はKL(pi||rho)。
候補数だけによるlog N_fのentropy誘因を除く。実際の混合sample分布のlog probabilityを使用。
推論のhierarchical/joint/事前分布補正meritはValidationで比較し、Test前に固定。
さらにRootのみ階層選択・後続は共同確率最大の規則も比較する。
これは後続FineAddの強制禁止ではなく、同じActorの共同確率からの確定選択である。

## 固定Validationと学習生値
正式平均はstrict-validフレームのみ。全4フレームで改善したとは、有効性と個別結果を確認せず主張しない。
|範囲|Dataset|方式|指標|BD-rate|有効/全フレーム|
|---|---|---|---|---:|---:|
{validation_table}

以下は各対照・訓練区間の生の平均であり、独立Test性能ではない。
|学習区間|更新数|平均Actual圧縮損失[%]|平均RD報酬|clip率|
|---|---:|---:|---:|---:|
{training_table}

後続操作のFamily分布はFollow_distribution.csv、Root/後続別の即時gainはActions.csvに保存する。

## Actual RD目的と勾配
R = -max_m ln(B_edited / B_GT,m(q_m))、m=D1,D2。
Bは73byte sideを含む実物理総bits。qはOriginal GT基準MPEG値。
GT全9点log-rate PCHIPの支持範囲内だけ補間。範囲外は旧方式と同じ明示端点ペナルティで、外挿しない。
共有Root後に独立継続を2本生成する場合、Rootは平均returnで更新する。
継続は編集前prefixを維持し、他方の同じ残り深度の残差returnをbaselineとして更新する。
Root勾配を差分returnだけに置換しない。離散Codecへpathwise勾配は仮定しない。
KLは訪問状態での局所正則化であり、累積将来KL目的の完全な不偏推定とは主張しない。

## 条件・独立性
AE=0/SR=2。9 Voxel Size=1/1.25/1.5/1.75/2/2.25/2.5/3/4（外部は登録された単位に従う）。
GT/MINEともOriginal GT点数がbpp分母。Original GT KNN16+MST法線、公式CTC法線ではない。
Train/Validation/Test入力とhashはprotocol.json。{protocol['independence']}。
Network単独の行動選択にMPEG値やTeacher最良候補を入力しない。状態取得にはNative呼出しを必要とする。
未観測の同count候補を同一と仮定せず、ordered X2と物理streamが実証済みの候補のみ統合。
各軌跡は未知入力同様に過去の探索証拠なしで開始し、2つの継続の証拠更新も独立化する。
Fine候補のquota案はcount層別の独立proposal抽出であり、未確認候補の等価性を主張する処理ではない。
proposal seedと条件付きの正確な方策log probabilityを保存する。

## 同条件Test結果（Akima、正式値のみ）
test=Actual更新済みv2、seed_test=v2更新前固定対照、old_self_test=旧自己探索78更新。
controls_testのRoute8_Networkは旧蒸留、TeacherはNative SR-count RDOである。
|範囲|Dataset|方式|指標|BD-rate|有効/全フレーム|
|---|---|---|---|---:|---:|
{table}

invalid曲線の全9点raw積分は別CSVの診断欄に保存し、正式平均には混ぜない。
PCHIP補助値、全点bits/PSNR、共通品質区間はresults.xlsx/CSVを参照。
先行研究の参考値との大小と、同じフレーム・法線・stream定義での直接比較は別である。
本実験だけから、評価条件の異なる先行論文より優れているとは断定しない。
既存Testを方式調整に再利用せず、新Testの結果を見た再学習・候補変更は行わない。

## 計算量と成果物
記録済み訓練更新時間合計：{timing:.1f}秒（対照実験を含む）。Native/特徴/Actual/MPEGを含む壁時計。
回帰テスト結果：`{regression}`。旧ASTテストのHEAD依存失敗を合格に置換しない。
対照実験と採否は`ablation_selection.json`。下表の3点報酬はBD-rateではない。
|対照|特徴|学習方式|更新数|新規Actual encode|3点診断平均報酬|全9点正式選定値|
|---|---|---|---:|---:|---:|---:|
{ablation_table}

全9点正式選定値は、有効フレームの平均D1/D2のうち悪い方である。
追加比較・キャッシュ整合性監査：`{diagnostic_brief}`。詳細は対応JSONを参照。
並列D案の初回試行は出力競合で中断し、未完の2更新は最終選定対象に含めない。
再試行は独立Actual出力領域を使用し、競合した元キャッシュは独立復号・再符号化で検証した。
対照実験は新規物理encode予算を揃える工学的screenであり、cache利用量と更新数は一致しない。
これだけで各特徴や比較勾配の因果的な性能改善を証明したとは主張しない。実数は選定JSONに記録する。
学習の生値、PG/KL/Root/Follow勾配、clip、更新、Family分布はTraining.csv/Actions.csv。
Rootのみと最終編集の差はRoot_follow.csv。生の曲線はlearning_raw.png、各RD図。
最良学習済みモデル：`{root/'final_trained_policy.pth'}`。
再現：`python -B train.py --test_route 8 --run-root {root} --stage status`。
未知入力の推論：`python -B -m experiments.route8.selfplay_v2.infer --checkpoint {root/'final_trained_policy.pth'} --input UNKNOWN.ply --voxel-size 2 --peak 1023 --output NEW_OUTPUT`。

## 限界
追加の訓練専用境界診断ではN1=0.80/0.75を比較した。bits不変でD1が悪化したため下限拡張は採用しなかった。
境界診断は固定反実仮想であり、Networkが獲得した性能に含めない。詳細はBoundary_probe.csv。
旧Train300軌跡でPrune参照baselineを引く係数分散も調べたが、約4.4%増えたため追加採用しなかった。
これは係数分散の予備診断であり、勾配分散そのものを測定した主張ではない。
特徴Cは最大4096個の現在Native活性位置の統計を使うが、符号化・MPEG評価点群の間引きは行わない。
学習更新の時間と、2本の継続を含むPlan/Actualあたりの時間は異なる。
局所の正報酬は9点BD-rate改善そのものではない。訓練損失低下や非ゼロ勾配を性能合格にしない。
正式値がない外部データは汎化成功と主張しない。−5%未達時は表の最良実測値のみを成果とする。
Train20フレームは独立物体20種類ではなく、外部データも訓練に含むためzero-shotデータセット汎化ではない。
'''
