"""Fixed disjoint validation: six real RD points, without Actor/replay updates."""
import json
from pathlib import Path
import numpy as np
import torch
from .compression_conditions import SPARSE_CONDITIONS, condition, set_condition
from ..cache.original_geometry_cache import OriginalGeometryCache
from utils.bdrate.curves import bd_rate


def validate(model, args, codec, frames, root, episode, writer):
    previous = condition(args)
    was_training = model.training
    curves = []
    args._inside_condition_validation = True
    model.eval()
    point_cache = OriginalGeometryCache(args.simple_cache_dir)
    try:
        for frame in frames:
            raw = point_cache.get(frame, loader=args.ply_loader)
            xyz = torch.from_numpy(raw.T.copy()).unsqueeze(0)
            points = []
            for index, (ae, sr) in enumerate(SPARSE_CONDITIONS):
                # Default route 3 measures all AE/SR at v=1. Explicit panels
                # are also saved with the checkpoint and used by BD testing.
                set_condition(args, dict(scale_ae=ae, scale_sr=sr,
                    voxel_size=args.conditional_validation_voxel_panel[index]))
                codec.prepare(xyz, frame)
                b = dict(codec.current_baseline)
                with torch.inference_mode():
                    edited = model(xyz, float(b['bit']))
                    m = codec.encode_edited(edited[0])
                points.append(dict(condition=condition(args), baseline_bits=b['bit'], mine_bits=m['bit'],
                    baseline_bpp=float(b['bit'])/len(raw), mine_bpp=float(m['bit'])/len(raw),
                    baseline_d1=b['sparsepcgc_decoded_d1_psnr'], mine_d1=m['sparsepcgc_decoded_d1_psnr'],
                    baseline_d2=b['sparsepcgc_decoded_d2_psnr'], mine_d2=m['sparsepcgc_decoded_d2_psnr'],
                    actual_percent=100.*(float(m['bit'])/float(b['bit'])-1.), action=model.last_action['audit']))
            results = {metric:bd_rate([r['baseline_bpp'] for r in points], [r['baseline_'+metric] for r in points],
                [r['mine_bpp'] for r in points], [r['mine_'+metric] for r in points]) for metric in ('d1','d2')}
            curves.append(dict(frame=frame, points=points, bd_rate=results))
        valid = [r['bd_rate'][m]['bd_rate_percent'] for r in curves for m in ('d1','d2') if r['bd_rate'][m]['status']=='ok']
        result = dict(episode=episode, frames=curves, mean_bd=float(np.mean(valid)) if len(valid)==2*len(curves) else None,
            role='model selection validation, separate from reserved final paper evaluation', actual_roundtrips=len(curves)*6)
        from utils.bdrate.io import json_safe
        with (Path(root)/('validation_%04d.json'%episode)).open('x') as handle:
            json.dump(json_safe(result), handle, indent=2)
        writer.write('SimpleFixedValidation: '+json.dumps(json_safe(result)))
        return result
    finally:
        set_condition(args, previous)
        args._inside_condition_validation = False
        model.train(was_training)
