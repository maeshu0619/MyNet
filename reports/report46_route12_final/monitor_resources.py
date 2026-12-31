"""Read-only sampled resources for explicitly named owned experiment processes."""
import argparse,csv,datetime,subprocess,time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--main',action='append',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--max-seconds',type=int,default=10800);a=p.parse_args()
    owners={int(s.split(':')[1]):s.split(':')[0] for s in a.main};start=time.monotonic()
    with a.output.open('x',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['time','arm','main_pid','processes','sum_rss_mib','sum_lifetime_cpu_percent','sampled_gpu_mib'])
        writer.writeheader()
        while time.monotonic()-start<a.max_seconds:
            processes={}
            for line in subprocess.check_output(['ps','-u','maejima','-o','pid=,ppid=,rss=,pcpu='],text=True).splitlines():
                pid,ppid,rss,cpu=line.split();processes[int(pid)]=(int(ppid),int(rss),float(cpu))
            active={pid:label for pid,label in owners.items() if pid in processes}
            if not active:break
            def ancestor(pid):
                seen=set()
                while pid in processes and pid not in seen:
                    if pid in active:return pid
                    seen.add(pid);pid=processes[pid][0]
            gpu={pid:0 for pid in active}
            for line in subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,used_memory','--format=csv,noheader,nounits'],text=True).splitlines():
                pid,memory=line.split(',');owner=ancestor(int(pid))
                if owner is not None:gpu[owner]+=int(memory.strip())
            for pid,label in active.items():
                children=[data for child,data in processes.items() if ancestor(child)==pid]
                writer.writerow(dict(time=datetime.datetime.now().astimezone().isoformat(),arm=label,main_pid=pid,processes=len(children),
                    sum_rss_mib=sum(v[1] for v in children)/1024.,sum_lifetime_cpu_percent=sum(v[2] for v in children),sampled_gpu_mib=gpu[pid]))
            stream.flush();time.sleep(15)

if __name__=='__main__':main()
