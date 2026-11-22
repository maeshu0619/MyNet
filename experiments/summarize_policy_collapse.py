"""Freeze live-log evidence and summarize finite policy-credit experiments.

All outputs use an exclusive new directory. Existing training logs and model
files are read only. Short training and same-frame oracle studies are labelled
separately from a held-out BD-rate evaluation.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def model_comparison(before, after):
    import torch
    from experiments.summarize_conditional_speed import tensor_differences
    initial = [torch.load(p/'initial_model.pth', map_location='cpu') for p in (before, after)]
    final = [torch.load(p/'experimental_model.pth', map_location='cpu')['model_state_dict'] for p in (before, after)]
    diffs = tensor_differences(final[0], final[1])
    gradients = [jsonl(p/'gradients.jsonl') for p in (before, after)]
    prefixes = ('StepLoss ', 'StepGeometry ', 'StepBits ', 'StepOps ')
    logs = []
    for path in (before, after):
        files = list((path/'logs').rglob('*.txt'))
        logs.append([line for file in files for line in file.read_text().splitlines()
                     if line.startswith(prefixes)])
    return dict(initial_differences=tensor_differences(*initial),
        final_different_tensors=len(diffs), final_max_absolute_difference=max(
            [d.get('max_absolute_difference', 0.) for d in diffs]+[0.]),
        logged_loss_bits_operations_exactly_equal=logs[0] == logs[1],
        gradient_modules_exactly_equal=[r['modules'] for r in gradients[0]] == [r['modules'] for r in gradients[1]],
        gradients_before=gradients[0], gradients_after=gradients[1])


def phase_summary(folder, fixed=False):
    from utils.bdrate.curves import bd_rate
    rows = jsonl(folder/'actual.jsonl')
    baseline = [r for r in rows if r['phase'] == [0, 0, 0]]
    if fixed:
        mine = [next(r for r in rows if r['condition_index'] == b['condition_index'] and r['phase'] != [0, 0, 0])
                for b in baseline]
        return dict(measurements=len(rows), baseline=baseline, mine=mine,
            selection='Fixed on longdress; no re-selection on loot; not a trained Network',
            bd_rate={m: bd_rate([r['bpp'] for r in baseline], [r[m+'_psnr'] for r in baseline],
                [r['bpp'] for r in mine], [r[m+'_psnr'] for r in mine]) for m in ('d1', 'd2')})


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--snapshot-from', type=Path, help='Reuse an already frozen live-log snapshot')
    opt = parser.parse_args()
    opt.out.mkdir(parents=True, exist_ok=False)
    frozen = opt.out/'live_snapshot'
    frozen.mkdir()
    live = Path('/data/maejima/log/20261122/MyNetwork_train')
    sources = [live/'pretrained/023533_SparsePCGC/compression_conditions.jsonl',
        live/'SparsePCGC/023533.txt', live/'SparsePCGC/023533_epi_metrics.csv',
        live/'SparsePCGC/023533_checkpoint_metrics_epi.csv']
    manifest = []
    for source in sources:
        target = frozen/source.name
        shutil.copyfile(opt.snapshot_from/source.name if opt.snapshot_from else source, target)
        manifest.append(dict(source=str(source), snapshot=str(target),
            sha256=hashlib.sha256(target.read_bytes()).hexdigest()))
    # Ignore a possibly incomplete last line of the copied live JSONL.
    records = []
    for line in (frozen/'compression_conditions.jsonl').read_text().splitlines():
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            break
    audits = []
    validations = []
    for line in (frozen/'023533.txt').read_text().splitlines():
        try:
            if line.startswith('AutonomousLearningAudit: '):
                audits.append(json.loads(line.split(': ', 1)[1]))
            elif line.startswith('CompressionConditionValidation: '):
                validations.append(json.loads(line.split(': ', 1)[1]))
        except json.JSONDecodeError:
            pass
    def no_op(r):
        return not any(r['counts'].values())
    good = [r for r in records if r['actual_percent'] < 0 and
        r['rd_objective'].get('reference_relative_cost', float('inf')) < 0 and
        r['rd_objective'].get('rd_reference', {}).get('available') and
        r['rd_objective'].get('reference_relative_rd', float('inf')) < 0]
    strict_quality = [r for r in records if r['actual_percent'] < 0 and
        r['mine_d1_mse'] <= r['baseline_d1_mse'] and r['mine_d2_mse'] <= r['baseline_d2_mse']]
    groups = defaultdict(list)
    for row in records:
        c = row['condition']
        groups[(c['scale_ae'], c['scale_sr'], c['voxel_size'])].append(row)
    conditions = []
    for key, own in sorted(groups.items()):
        recent = own[-50:]
        conditions.append(dict(ae=key[0], sr=key[1], voxel_size=key[2], n=len(own),
            negative_actions=sum(r['actual_percent'] < 0 for r in own),
            recent_n=len(recent), recent_actual_mean=float(np.mean([r['actual_percent'] for r in recent])),
            recent_surrogate_mae=float(np.mean([abs(r['surrogate_signed_error_percent']) for r in recent])),
            recent_no_op_count=sum(no_op(r) for r in recent)))
    with (frozen/'023533_epi_metrics.csv').open() as f:
        episodes = list(csv.DictReader(f))
    result = dict(commit=(opt.root/'head.txt').read_text().strip(), manifest=manifest,
        live=dict(steps=len(records), last_step=records[-1]['step'],
            negative_actual_actions=sum(r['actual_percent'] < 0 for r in records),
            genuinely_profitable_observed_actions=len(good),
            negative_rate_and_both_decoded_mse_nondegraded=len(strict_quality),
            profitable_definition='C<0 AND cost relative to no-edit<0 AND both RD references available AND relative RD<0',
            profitable_records=good, no_op_count=sum(no_op(r) for r in records),
            no_op_last500=sum(no_op(r) for r in records[-500:]),
            rd_teacher_available=sum(r['rd_objective'].get('rd_reference', {}).get('available', False) for r in records),
            last500_native_mean=float(np.mean([r['native_context_preference'] for r in audits[-500:]])),
            latest_exploration_audit=audits[-1], latest_validation_panel=validations[-6:],
            latest_validation_measurements=sum(r['count'] for r in validations[-6:]),
            latest_validation_is_mixed_voxel_panel=True, conditions=conditions,
            episodes=[{k:r[k] for k in ('episode', 'actual_compression', 'geom')} for r in episodes]),
        true_one_step=model_comparison(opt.root/'actual_before', opt.root/'actual_final'),
        false_one_step=model_comparison(opt.root/'false_before', opt.root/'false_after'),
        map_probe=jsonl(opt.root/'greedy_map/amount_probabilities.jsonl'),
        aggregate_probe=jsonl(opt.root/'greedy_aggregate/amount_probabilities.jsonl'),
        aggregate_actual=json.loads((opt.root/'aggregate_actual_v4/result.json').read_text()),
        aggregate_same_quality_diagnostic=json.loads((opt.root/'aggregate_rd_diagnostic.json').read_text()),
        paired_training_comparison=json.loads((opt.root/'paired_training_comparison.json').read_text()),
        false_control_repeat=json.loads((opt.root/'false_control_repeat.json').read_text()),
        paired_synthetic_forward=json.loads((opt.root/'forward_preservation.json').read_text()),
        phase_training_oracle=json.loads((opt.root/'phase_summary.json').read_text()),
        phase_fixed_transfer=phase_summary(opt.root/'phase_fixed_loot', fixed=True),
        axis_training_oracle=json.loads((opt.root/'axis_summary.json').read_text()),
        tests=(opt.root/'final_tests_v2.stdout').read_text(),
        findings=[
            dict(problem='探索中のActualと決定論的推論が乖離',
                evidence='30.pth: P(no-op)=0.489–0.491、合計編集確率=0.509–0.511でも単一MAPは全操作no-op。固定Validationの6条件48件もC=0。',
                cause='編集確率が15個の正のAmount binへ分散。MAPは期待圧縮性能の最大化ではない。',
                action='集約確率による選択を独立実験。Actual -0.231%だが同等品質Rate差D1 +0.151%、D2 +0.139%のため未採用。',
                status='現象確認。選択規則だけでは未解決。'),
            dict(problem='Amount条件付き操作順序の余分な微分',
                evidence='サンプルFine AmountがNormalのscore項と条件付き操作順序の再パラメータ化経路の両方を通る。数式fixtureで更新方向の反転を再現。',
                cause='離散score推定で条件に使うサンプル行動を固定していなかった。',
                action='sampled_operation_order_logitsでサンプル由来の操作比率をdetach。実行確率と座標は保持。',
                status='計算経路を修正。長期性能改善は未確認。'),
            dict(problem='未使用のWhere/Patch/操作順序に方策勾配',
                evidence='全操作予算ゼロでもPatch allocation・level・順序をsampleし、そのlog probabilityをActual損失へ加算していた。',
                cause='実行点群に影響しない確率変数を周辺化していなかった。期待勾配ゼロの項が有限標本とclipへ混入。',
                action='ゼロ予算のexecutorを早期終了。未使用levelと非稼働操作の順序を周辺化。Amountのno-op学習は維持。',
                status='修正・64テスト合格・合成9条件forward一致。'),
            dict(problem='改善行動の希少性と定着不足',
                evidence='圧縮率が負の行動は存在。目的関数と平均RD補助指標でも有利な行動、およびD1/D2同条件非悪化の行動は別々に集計。',
                cause='主な信号は1つのPlan全体のActual方策勾配。回帰ReplayはActorの自己模倣ではなく、共同Actorは旧prefix参照を利用しない。',
                action='次段階では訓練データの実行latent/trajectoryとbehavior確率を保存し、Actualで有利だった行動の方策回帰・trust-region更新を独立比較する。',
                status='根本的な学習効率は未解決。Qの相関だけで正解行動を強制しない。'),
            dict(problem='旧単一条件C≈-5%とBD-rateの混同',
                evidence='同一条件のActual差は1つのRD点。今回の集約選択でもRateだけなら負だが同等品質差では正だった。',
                cause='PSNR低下とBaseline RD曲線の傾きが符号量削減を打ち消す。',
                action='GT基準D1/D2、全stream bits、共通PSNR範囲の積分を維持。',
                status='評価値の補正・PSNR同値扱いは実施しない。論文優位性は未達。')],
        limitations=['No long-run corrected-policy convergence claim',
            'No matched paper comparison: paper and evaluation protocol not supplied',
            'Coordinate-frame experiments are not micro Voxel editing or learned Network performance',
            'Loot was unseen by the phase selector only; it is in the current Network training set',
            'No-op aggregation alternative not adopted: raw gain includes measured quality loss',
            'Timing under live concurrent training is not a controlled speed benchmark'])
    for name in ('true_before6', 'true_after6'):
        path = opt.root/name
        if (path/'completed.json').is_file():
            result[name] = dict(actual=jsonl(path/'checkpoints/compression_conditions.jsonl'),
                gradients=jsonl(path/'gradients.jsonl'))
    (opt.out/'analysis.json').write_text(json.dumps(result, indent=2, allow_nan=False))
    from openpyxl import Workbook
    book = Workbook()
    sheet = book.active
    sheet.title = 'conditions'
    sheet.append(list(conditions[0]))
    for row in conditions:
        sheet.append(list(row.values()))
    sheet = book.create_sheet('episodes')
    sheet.append(['Episode', 'Actual compression %', 'Geometry'])
    for row in episodes:
        sheet.append([int(row['episode']), float(row['actual_compression']), float(row['geom'])])
    sheet = book.create_sheet('credit gradients')
    sheet.append(['module', 'capture L2 before', 'capture L2 after', 'clipped L2 before', 'clipped L2 after', 'update L2 before', 'update L2 after'])
    a, b = result['true_one_step']['gradients_before'][0], result['true_one_step']['gradients_after'][0]
    for name, before in a['modules'].items():
        after = b['modules'][name]
        sheet.append([name]+[r[k] for k in ('policy_capture_l2', 'clipped_l2', 'update_l2') for r in (before, after)])
    sheet = book.create_sheet('alternative phase BD')
    sheet.append(['study', 'metric', 'BD-rate %', 'status', 'selection'])
    for name in ('phase_training_oracle', 'phase_fixed_transfer', 'axis_training_oracle'):
        for metric, r in result[name]['bd_rate'].items():
            sheet.append([name, metric, r['bd_rate_percent'], r['status'],
                'same-frame finite oracle' if name.endswith('oracle') else 'fixed on longdress, measured on loot'])
    sheet = book.create_sheet('limitations')
    for value in result['limitations']:
        sheet.append([value])
    sheet = book.create_sheet('原因と対応', 0)
    sheet.append(['問題', '根拠', '原因', '対応・次の実験', '判定'])
    for finding in result['findings']:
        sheet.append(list(finding.values()))
    from openpyxl.styles import Alignment
    for row in sheet:
        for cell in row:
            cell.alignment = Alignment(wrap_text=True, vertical='top')
    for column, width in zip('ABCDE', (28, 72, 62, 78, 48)):
        sheet.column_dimensions[column].width = width
    for row in range(2, sheet.max_row+1):
        sheet.row_dimensions[row].height = 95
    sheet.freeze_panes = 'A2'
    book.save(opt.out/'analysis.xlsx')
    print(json.dumps(dict(steps=len(records), profitable=len(good), conditions=conditions,
        false=result['false_one_step']['final_max_absolute_difference'],
        phase_fixed_bd=result['phase_fixed_transfer']['bd_rate']), indent=2))


if __name__ == '__main__':
    main()
