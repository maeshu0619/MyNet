"""Summarize measured timing and render physical RD tables without new evaluation."""
import csv,json,statistics,hashlib,subprocess,sys
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
OUT=Path(__file__).resolve().parent;REPO=OUT.parents[1];sys.path.insert(0,str(REPO))
from experiments.route12.safe_monitor import png
BASE=Path('/data/maejima/log/independent_experiments')
def main():
    rows=json.loads((BASE/'report44_e26_joint_cpu/history.json').read_text())
    times=[r['update_seconds'] for r in rows]
    validation_times=[]
    for e,n in [(26,8),(45,8),(60,8),(26,16)]:
        value=json.loads((BASE/f'report44_e{e}_development{n}_cpu/evaluation.json').read_text())
        validation_times.append(sum(r['seconds'] for r in value['series']))
    forecasts={}
    for n in [32,64,128]:
        train=n*statistics.mean(times);valid=(n//8)*statistics.mean(validation_times)
        forecasts[n]=dict(training_hours=train/3600,periodic_development_hours=valid/3600,
            with_measured_report43_cold_initial_hours=(train+valid+4183)/3600,planned_training_steps=9*n)
    report=dict(backend='CPU only; no fresh hybrid timing',completed_curves=len(rows),
        training_seconds_mean=statistics.mean(times),training_seconds_median=statistics.median(times),
        training_seconds_p95=sorted(times)[min(len(times)-1,int(.95*len(times)))],
        actual_training=sum(r['new_actual'] for r in rows),
        peak_main_rss_mib=max(r['main_peak_rss_mib'] for r in rows),
        measured_development_seconds=validation_times,forecast=forecasts,
        limits='Observed concurrent-server/cache mixture, not cold/hybrid benchmark; add scheduling/contention margin. Initial 4183s is Report43 cold CPU evidence, not a new measurement.')
    (OUT/'submission_timing.json').write_text(json.dumps(report,indent=2))
    plots=OUT/'rd_plots';plots.mkdir(exist_ok=True)
    for e,n in [(26,8),(45,8),(60,8),(26,16)]:
        file=BASE/f'report44_rd_e{e}_{n}/rd_points.csv'
        if not file.exists():continue
        with file.open() as f:points=list(csv.DictReader(f))
        names=list(dict.fromkeys(r['series'] for r in points))
        for axis in ['d1','d2']:
            fig,axes=plt.subplots(2,2,figsize=(11,8))
            for ax,name in zip(axes.flat,names):
                for method in ['native','selected']:
                    values=[r for r in points if r['series']==name and r['method']==method]
                    values.sort(key=lambda r:float(r['q']))
                    ax.plot([float(r['bpp_original_gt']) for r in values],[float(r[axis+'_psnr']) for r in values],'.-',label=method)
                ax.set_title(name.split('/')[1].split('_')[1]);ax.set_xlabel('Physical total bpp / original GT count');ax.set_ylabel(axis.upper()+' PSNR (dB)');ax.legend()
            fig.suptitle(f'CPU measured nine-point RD: epsilon0={e/100:.2f}, curves={n}');fig.tight_layout()
            fig.savefig(plots/f'e{e}_{n}_{axis}.svg');png(fig,plots/f'e{e}_{n}_{axis}.png')
    protected=json.loads((OUT/'before_hashes.json').read_text())
    equality={name:hashlib.sha256((REPO/name).read_bytes()).hexdigest()==h for name,h in protected.items()}
    diff=subprocess.check_output(['git','diff'],cwd=str(REPO))
    (OUT/'submission_integrity.json').write_text(json.dumps(dict(protected_files=equality,all_protected_unchanged=all(equality.values()),
        preexisting_tracked_diff_preserved=diff==(OUT/'git_before.patch').read_bytes(),new_changes_scope='Report44 files and new root README; no old source/checkpoint overwrite'),indent=2))
    assert all(equality.values())
    print('Measured forecast saved; protected assets unchanged; RD plots use physical points only.')
if __name__=='__main__':main()
