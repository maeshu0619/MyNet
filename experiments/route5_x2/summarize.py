"""保存済み実測だけからCSV・Excel・曲線を作る。訓練を再実行しない。"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from utils.bdrate.io import save_json,sha256


def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--rd',type=Path)
    p.add_argument('--output',type=Path,required=True);args=p.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    rows=[json.loads(s)for s in(args.run/'steps.jsonl').read_text().splitlines()];new_updates=len(rows);flat=[]
    arguments=json.loads((args.run/'config.json').read_text())['arguments']
    if arguments.get('route5_resume'):
        recovered=Path(arguments['route5_resume']).parent/'recovered_update.json'
        if recovered.is_file():
            initial=json.loads(recovered.read_text())
            if rows and initial['step']<rows[0]['step']:rows.insert(0,initial)
    for r in rows:
        for view,v in enumerate(r['views']):
            row=dict(step=r['step'],view=view,source=v['source'],GT_bits=v['GT_bits'],MINE_bits=v['MINE_bits'],
                rate=v['rate_percent'],CD=v['CD'],objective=v['objective'],Add=v['operations']['Add'],Prune=v['operations']['Prune'],
                budget=v['requested_budget'],charge=v['operations']['realized_charge'],Keep_probability=v['Keep_probability'],
                decisions=v['decisions'],exhausted=v['exhausted'],actual_seconds=v['actual_seconds'],step_seconds=r['seconds'],
                clipped=r['learning']['clipped'],gradient_L2=r['learning']['raw_L2'],CPU_peak_RSS_MiB=r['CPU_peak_RSS_MiB'],
                Native_CUDA_peak_MiB=v['Native_CUDA_peak_MiB'])
            for role,g in r['learning']['gradients'].items():
                for kind in ('rate','CD','before_clip','after_clip','update'):
                    for metric,value in g[kind].items():row[role+'_'+kind+'_'+metric]=value
                row[role+'_relative_update']=g['relative_update']
            flat.append(row)
    with(out/'training.csv').open('x')as f:
        writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    validation=[]
    for f in sorted(args.run.glob('validation*/summary.json')):
        d=json.loads(f.read_text())
        validation.append(dict(check=f.parent.name,**{k:v for k,v in d.items()if k!='rows'}))
    rd=[]
    if args.rd:
        rd=[json.loads(s)for s in(args.rd/'points.jsonl').read_text().splitlines()]
    import openpyxl
    book=openpyxl.Workbook();book.remove(book.active)
    def sheet(name,data):
        ws=book.create_sheet(name)
        if not data:return
        keys=sorted({k for r in data for k in r});ws.append(keys)
        for r in data:
            values=[]
            for k in keys:
                value=json.dumps(r.get(k),ensure_ascii=False)if isinstance(r.get(k),(dict,list))else r.get(k)
                if isinstance(value,str)and len(value)>32000:value='完全な構造/座標は保存済みJSONLと各measurement.jsonを参照（Excelセル長制限）'
                values.append(value)
            ws.append(values)
        ws.freeze_panes='A2';ws.auto_filter.ref=ws.dimensions
    sheet('Training',flat);sheet('Validation',validation);sheet('Actual_RD_points',rd)
    sheet('Pilot',[dict(views=k,**v)for k,v in json.loads((args.run/'pilot.json').read_text())['results'].items()]if(args.run/'pilot.json').exists()else[])
    sheet('Conditions',[dict(key=k,value=v)for k,v in json.loads((args.run/'config.json').read_text())['config'].items()])
    book.save(out/'results.xlsx')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(3,2,figsize=(12,10),sharex=True)
    for ax,key,title in zip(axes.flat,['rate','CD','Add','Prune','Keep_probability','gradient_L2'],
            ['Actual rate change [%]','Edited Chamfer (squared)','Add voxels','Prune voxels','P(Keep)','Gradient L2 before clip']):
        x=np.array([r['step']for r in flat]);y=np.array([r[key]for r in flat]);ax.scatter(x,y,s=8,alpha=.5)
        means=[np.mean([r[key]for r in flat if max(0,i-7)<=r['step']<=i])for i in range(1,len(rows)+1)]
        ax.plot(range(1,len(rows)+1),means,label='8-step rolling mean');ax.set_title(title);ax.grid(alpha=.3)
    fig.tight_layout();fig.savefig(out/'learning.png',dpi=160);plt.close(fig)
    if rd:
        fig,axes=plt.subplots(2,4,figsize=(16,8))
        sources=sorted(set(r['source']for r in rd if r['role']=='test'))
        for j,s in enumerate(sources):
            for k,metric in enumerate(('d1','d2')):
                ax=axes[k,j]
                for name in sorted(set(r['method']for r in rd)):
                    a=sorted([r for r in rd if r['source']==s and r['method']==name],key=lambda r:r['bpp'])
                    ax.plot([r['bpp']for r in a],[r['sparsepcgc_decoded_'+metric+'_psnr']for r in a],'o-',label=name)
                ax.set_title(Path(s).stem+' '+metric.upper());ax.set_xlabel('bpp / Original GT count');ax.set_ylabel('PSNR [dB]');ax.grid(alpha=.3);ax.legend()
        fig.tight_layout();fig.savefig(out/'test_RD_representative_points.png',dpi=160);plt.close(fig)
    baseline=json.loads((ROOT/'experiments/route5_x2/baseline.json').read_text())
    changed=[path for path,h in baseline['sha256'].items()if not Path(path).is_file()or sha256(path)!=h]
    summary=dict(optimizer_steps=len(rows),evaluated_plans=len(flat),negative_plan_fraction=float(np.mean([r['rate']<0 for r in flat])),
        rate_min=min(r['rate']for r in flat),rate_mean=float(np.mean([r['rate']for r in flat])),
        clip_fraction=float(np.mean([r['clipped']for r in flat])),Keep_fraction=float(np.mean([r['charge']==0 for r in flat])),
        mean_step_seconds=float(np.mean([r['seconds']for r in rows])),
        mean_step_seconds_scope='Encoder forward + Plan生成 + MINE Actual + backward/update。固定GT準備/読出し・Validation・checkpoint書出しは別。',
        resumed_run_wall_seconds=(args.run/'completed.json').stat().st_mtime-(args.run/'config.json').stat().st_mtime,
        resumed_run_new_optimizer_updates=new_updates,
        resumed_run_wall_seconds_per_update=((args.run/'completed.json').stat().st_mtime-(args.run/'config.json').stat().st_mtime)/new_updates,
        validation=validation,protected_hash_changes=changed,
        performance_target='Rate<=-10%, D1/D2 BD-rate<=-5%; 実測による判定のみ')
    save_json(out/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()
