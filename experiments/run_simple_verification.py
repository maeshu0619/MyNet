"""Sequential finite Actual checks; monitor only this experiment's processes."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time


def descendants(pid):
    result={pid}
    try:
        children=Path('/proc/%d/task/%d/children'%(pid,pid)).read_text().split()
        for child in children:result.update(descendants(int(child)))
    except (FileNotFoundError,ProcessLookupError):pass
    return result


def run(command, root, name):
    with (root/(name+'.stdout')).open('x') as output:
        process=subprocess.Popen(command,stdout=output,stderr=subprocess.STDOUT)
        while process.poll() is None:
            pids=descendants(process.pid)
            try:
                raw=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory',
                    '--format=csv,noheader,nounits'],text=True,stderr=subprocess.DEVNULL)
                gpu={int(parts[0]):float(parts[1]) for line in raw.splitlines()
                     for parts in [line.split(',')] if int(parts[0]) in pids}
            except (OSError,subprocess.SubprocessError,ValueError):gpu={}
            rss={}
            for pid in pids:
                try:
                    fields=Path('/proc/%d/status'%pid).read_text().splitlines()
                    rss[pid]=next(float(s.split()[1])/1024. for s in fields if s.startswith('VmRSS:'))
                except (FileNotFoundError,StopIteration,ProcessLookupError):pass
            with (root/(name+'.resources.jsonl')).open('a') as handle:
                handle.write(json.dumps(dict(time=time.time(),main_pid=process.pid,gpu_mib=gpu,rss_mib=rss))+'\n')
            time.sleep(2.)
        if process.returncode:raise subprocess.CalledProcessError(process.returncode,command)


def main():
    p=argparse.ArgumentParser(__doc__);p.add_argument('--root',type=Path,required=True)
    p.add_argument('--steps',type=int,default=60);opt=p.parse_args();root=opt.root
    python='/home/maejima/miniconda3/envs/myOA/bin/python'
    cache=root/'simple_shared_cache';native=root/'native_shared'
    base=[python,'-B','train.py','--test_route','3','--max_train_steps','6',
        '--train_full_cloud_val_frames','0','--mail_notify','false','--deterministic','true',
        '--simple_cache_dir',str(cache),'--heuristic_guidance_online_cache_dir',str(native)]
    run(base+['--log_root',str(root/'simple_warm/logs'),'--out_path',str(root/'simple_warm/checkpoints'),
        '--sparsepcgc_tmp_dir',str(root/'simple_warm/tmp')],root,'simple_warm')
    run([python,'-B','experiments/probe_simple_action_space.py','--out',str(root/'action_space'),
         '--cache',str(cache),'--native',str(native)],root,'action_space')
    run([python,'-B','experiments/verify_simple_learning.py','--out',str(root/'simple_learning'),
         '--cache',str(cache),'--native',str(native),'--steps',str(opt.steps)],root,'simple_learning')
    (root/'finite_runs_completed.json').write_text(json.dumps(dict(complete=True,sanity_steps=opt.steps)))


if __name__=='__main__':main()
