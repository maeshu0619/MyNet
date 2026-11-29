"""Append the pre-registered RD-pool selector after the primary frozen study."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import os
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    while not (a.root/'report_completed.json').exists():time.sleep(10)
    with (a.root.parent/'rd_pool_oracle.stdout.txt').open('x') as out,(a.root.parent/'rd_pool_oracle.stderr.txt').open('x') as err:
        start=time.perf_counter()
        result=subprocess.run([sys.executable,'-B',str(Path(__file__).with_name('rd_pool_oracle.py')),'--root',str(a.root)],stdout=out,stderr=err)
    if result.returncode:raise RuntimeError('Registered RD pool selector failed')
    from experiments.route4_frozen_rd.runner import Study
    from experiments.route4_frozen_rd.report import generate
    from utils.bdrate.io import save_json
    study=Study(a.root,'report_with_oracle')
    try:
        output=generate(study)
        save_json(a.root/'final_results.json',dict(report_directory=str(output),oracle_extra_seconds=time.perf_counter()-start,
            main_report_retained=True,all_stages_complete=True))
        print('FINAL_RESULTS',output,flush=True)
    finally:study.close()


if __name__=='__main__':main()
