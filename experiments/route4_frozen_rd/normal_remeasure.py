"""Re-measure saved Validation decodes after a pre-test normal sign audit."""
import json
from pathlib import Path
import time
from utils.bdrate.io import save_json,sha256
from utils.bdrate.metrics import evaluate


def remeasure(study,rows):
    final=study.folder/'pilot_normals_v2.json'
    if final.exists():return json.loads(final.read_text())
    folder=study.folder/'pilot_normals_v2';folder.mkdir(exist_ok=True)
    cache={};output=[]
    for index,r in enumerate(rows):
        normal=study.normals(r['gt'])
        key=(r['gt'],sha256(r['codec']['decoded_path']),sha256(normal))
        if key not in cache:
            dst=folder/('metrics_'+str(index))
            if (dst/'result.json').exists():metric=json.loads((dst/'result.json').read_text())
            else:
                if dst.exists():dst=folder/('metrics_'+str(index)+'_retry'+str(time.time_ns()))
                dst.mkdir()
                metric=evaluate(study.metric_gt(r['gt']),r['codec']['decoded_path'],dst,study.args.pc_error,1023.,str(normal))
                study.fresh['metric_pairs']+=1
                save_json(dst/'result.json',metric)
            if metric['d1_psnr']!=r['d1_psnr'] or metric['d1_mse']!=r['d1_mse']:
                raise RuntimeError('Changing GT normal signs unexpectedly changed D1; investigate before selecting settings')
            cache[key]=metric
        metric=cache[key]
        item=dict(r,**metric,legacy_normal_metrics={k:r[k] for k in ['d1_psnr','d2_psnr','d1_mse','d2_mse']},
            normal_convention_version=2,source_measurement_file=r['file'],
            metric_reuse='Actual remeasurement of an immutable decode using version-2 GT normals')
        path=folder/('measurement_'+str(index)+'.json')
        item['file']=str(path)
        if not path.exists():save_json(path,item)
        output.append(item)
        print('NORMAL_REMEASURE',index+1,'/',len(rows),Path(r['gt']).stem,r['label'],
            'D1 invariant',metric['d1_psnr'],'D2 old/new',r['d2_psnr'],metric['d2_psnr'],flush=True)
    save_json(final,output)
    return output
