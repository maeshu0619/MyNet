"""Training-only measured RD references, with no extrapolation or test labels."""
import hashlib
import json
from pathlib import Path
import numpy as np
from scipy.interpolate import PchipInterpolator


def frame_identity(path):
    p=Path(path).resolve();s=p.stat()
    return dict(path=str(p),size=s.st_size,mtime_ns=s.st_mtime_ns,ctime_ns=s.st_ctime_ns)


def frame_key(path):
    return hashlib.sha256(json.dumps(frame_identity(path),sort_keys=True).encode()).hexdigest()


def frontier(rows, metric):
    """Pareto baseline: discard points dominated by >= quality at <= bits.

    Equal-quality points retain the smallest actual rate. We explicitly log
    this achievable envelope instead of silently sorting nonmonotone samples.
    Interpolation uses monotone log-rate PCHIP and NEVER extrapolates.
    """
    points={}
    for r in rows:
        q,b=float(r[metric]),float(r['bits'])
        if np.isfinite(q) and np.isfinite(b) and b>0:points[q]=min(points.get(q,float('inf')),b)
    keep=[];best=float('inf')
    for q in sorted(points,reverse=True):
        if points[q]<best:keep.append((q,points[q]));best=points[q]
    return list(reversed(keep))


def equivalent_bits(rows, metric, psnr):
    points=frontier(rows,metric)
    if len(points)<2:return None,'insufficient_monotone_points'
    q=np.asarray([p[0] for p in points]);r=np.log10([p[1] for p in points])
    if not np.isfinite(psnr) or not q[0]<=psnr<=q[-1]:return None,'outside_measured_PSNR_range'
    return float(10.**PchipInterpolator(q,r,extrapolate=False)(psnr)),'measured_training_GT_Pareto_PCHIP'


class TrainingRDCurves:
    def __init__(self, root):
        self.root=Path(root).expanduser() if root else None
        self.cache={}

    def observe_training(self,args,baseline):
        """Persist already-paid-for GT roundtrips; never encode extra plans.

        An explicitly supplied offline bank is immutable. Only the NEW run's
        private collection bank is updated; validation cannot call this path.
        """
        if not getattr(args,'_conditional_collect_training_curves',False):return
        from utils.bdrate.io import sha256
        self.root.mkdir(parents=True,exist_ok=True)
        path=self.root/(frame_key(args._current_input_file)+'.json')
        if path.is_file():payload=json.loads(path.read_text())
        else:
            filenames=(args.sparsepcgc_ckptdir,args.sparsepcgc_ckptdir_ae,args.sparsepcgc_ckptdir_sr,args.conditional_rd_pc_error)
            payload=dict(schema='training_GT_RD_v1',split='training',frame=frame_identity(args._current_input_file),
                codec_sha256={str(Path(f).resolve()):sha256(f) for f in filenames},
                resolution=float(args.sparsepcgc_psnr_resolution),measurements=[])
        point=dict(voxel_size=float(args.sparsepcgc_voxel_size),scale_ae=int(args.sparsepcgc_scale_ae),scale_sr=int(args.sparsepcgc_scale_sr))
        if any(r['condition']==point for r in payload['measurements']):return
        payload['measurements'].append(dict(condition=point,bits=float(baseline['bit']),
            d1=float(baseline['sparsepcgc_decoded_d1_psnr']),d2=float(baseline['sparsepcgc_decoded_d2_psnr'])))
        import os,tempfile
        fd,name=tempfile.mkstemp(dir=str(self.root),prefix='.rd_pending_')
        try:
            with os.fdopen(fd,'w') as f:json.dump(payload,f)
            os.replace(name,str(path))
        finally:
            if Path(name).exists():Path(name).unlink()

    def get(self, args):
        if self.root is None:return None,'training_curve_bank_not_configured'
        identity=frame_identity(args._current_input_file);key=frame_key(args._current_input_file)
        path=self.root/(key+'.json')
        if not path.is_file():return None,'training_GT_curve_not_precomputed'
        stamp=(str(path),path.stat().st_mtime_ns,path.stat().st_size)
        if stamp not in self.cache:
            payload=json.loads(path.read_text())
            if payload.get('split')!='training' or payload['frame']!=identity:
                raise ValueError('RD reference is not a matching training-GT curve')
            if all(hasattr(args,k) for k in ('sparsepcgc_ckptdir','sparsepcgc_ckptdir_ae','sparsepcgc_ckptdir_sr','conditional_rd_pc_error')):
                expected={str(Path(getattr(args,k)).resolve()) for k in ('sparsepcgc_ckptdir','sparsepcgc_ckptdir_ae','sparsepcgc_ckptdir_sr','conditional_rd_pc_error')}
                if not expected<=set(payload['codec_sha256']):raise ValueError('RD bank belongs to a different codec / metric configuration')
            from utils.bdrate.io import sha256
            for filename,digest in payload['codec_sha256'].items():
                if sha256(filename)!=digest:raise ValueError('RD bank codec weights / metric changed')
            self.cache={stamp:payload}
        return self.cache[stamp],None

    def evaluate(self,args,mine):
        payload,reason=self.get(args)
        if payload is None:return dict(available=False,reason=reason,values={})
        resolution=float(payload['resolution'])
        if resolution!=float(args.sparsepcgc_psnr_resolution):raise ValueError('RD reference peak mismatch')
        values={};details={}
        bits=float(mine.get('file_size',mine.get('bit')))
        for metric in ('d1','d2'):
            # Same raw GT, same metric and peak as the bank. Do not quantize q
            # or declare nearby PSNR values equal.
            mse=float(mine['sparsepcgc_decoded_'+metric+'_mse'])
            q=10*np.log10(3*resolution**2/mse) if mse>0 else float('inf')
            reference,status=equivalent_bits(payload['measurements'],metric,q)
            details[metric]=dict(psnr=float(q),reference_bits=reference,status=status)
            if reference is not None:values[metric]=100*(bits/reference-1.)
        return dict(available=len(values)==2,reason=None if len(values)==2 else 'incomplete_common_interpolation_range',
                    values=values,details=details,curve=str(self.root/(frame_key(args._current_input_file)+'.json')))
