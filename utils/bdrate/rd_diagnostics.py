"""Explain rate/quality gaps; the name avoids MinkowskiEngine's diagnostics module."""
import math

from .curves import bd_rate


def rate_differences(rows):
    """Pair equal codec settings, preserving sub-dB quality differences."""
    pairs = {}
    for row in rows:
        if row.get('status') == 'ok':
            pairs.setdefault((row['cloud'], row['rate_index']), {})[row['series']] = row
    output = []
    for (cloud, index), pair in sorted(pairs.items()):
        if 'Baseline' not in pair or 'MINE' not in pair:
            continue
        baseline, mine = pair['Baseline'], pair['MINE']
        if baseline['parameters'] != mine['parameters']:
            raise ValueError('Cannot pair different codec settings')
        record = dict(cloud=cloud, rate_index=index, parameters=baseline['parameters'],
                      original_points=baseline['original_points'],
                      baseline_bits=baseline['bits'], mine_bits=mine['bits'],
                      same_setting_rate_change_percent=100.*(mine['bits']/baseline['bits']-1.),
                      baseline_bpp=baseline['bpp'], mine_bpp=mine['bpp'])
        if baseline.get('streams') and mine.get('streams'):
            # SparsePCGC's second stream includes AE bytes as well as metadata;
            # it must not be labelled merely "header overhead".
            first_before = 8*baseline['streams'][0]['bytes']
            first_after = 8*mine['streams'][0]['bytes']
            record.update(baseline_first_stream_bits=first_before,
                          mine_first_stream_bits=first_after,
                          baseline_other_stream_bits=baseline['bits']-first_before,
                          mine_other_stream_bits=mine['bits']-first_after)
        for metric in ('d1', 'd2'):
            field = metric + '_psnr'
            if field in baseline and field in mine:
                record['baseline_'+field] = baseline[field]
                record['mine_'+field] = mine[field]
                difference = mine[field]-baseline[field]
                record[metric+'_psnr_change_db'] = difference
                if math.isfinite(difference):
                    record[metric+'_mse_ratio_from_psnr'] = 10.**(-difference/10.)
        output.append(record)
    return output


def rd_gap_decomposition(rows):
    """Algebraic counterfactual decomposition on the SAME measured overlap.

    Intermediate curve = measured MINE rates at Baseline qualities. This is NOT
    a measured achievable codec. Mean log-rate differences add exactly:
       actual = (intermediate - baseline) + (actual - intermediate).
    Percentages compose multiplicatively, not by direct addition.
    """
    output = []
    for cloud in sorted({row['cloud'] for row in rows}):
        selected = {series: sorted([row for row in rows if row['cloud'] == cloud
                                   and row['series'] == series], key=lambda row: row['rate_index'])
                    for series in ('Baseline', 'MINE')}
        baseline, mine = selected['Baseline'], selected['MINE']
        if not baseline or len(baseline) != len(mine):
            continue
        if any(a['rate_index'] != b['rate_index'] or a['parameters'] != b['parameters']
               for a, b in zip(baseline, mine)):
            continue
        if any(row.get('status') != 'ok' for row in baseline+mine):
            continue
        br, mr = [r['bpp'] for r in baseline], [r['bpp'] for r in mine]
        for metric in ('d1', 'd2'):
            if any(metric+'_psnr' not in row for row in baseline+mine):
                continue
            bq, mq = ([r[metric+'_psnr'] for r in series] for series in (baseline, mine))
            actual = bd_rate(br, bq, mr, mq)
            record = dict(cloud=cloud, metric=metric, status=actual['status'],
                          interpretation='algebraic counterfactual, NOT separate measured effects',
                          actual_bd_rate_percent=actual.get('bd_rate_percent'))
            if actual['status'] != 'ok':
                record['error'] = actual.get('error')
                output.append(record)
                continue
            interval = (actual['psnr_low'], actual['psnr_high'])
            rate = bd_rate(br, bq, mr, bq, interval=interval)
            quality = bd_rate(mr, bq, mr, mq, interval=interval)
            record.update(psnr_low=interval[0], psnr_high=interval[1])
            if rate['status'] == quality['status'] == 'ok':
                record.update(
                    rate_only_counterfactual_percent=rate['bd_rate_percent'],
                    quality_shift_component_percent=quality['bd_rate_percent'],
                    log10_additivity_error=actual['mean_log10_rate_delta']
                    - rate['mean_log10_rate_delta']-quality['mean_log10_rate_delta'])
            else:
                record['decomposition_error'] = 'Counterfactual curve invalid; no repaired result invented'
            output.append(record)
    return output
