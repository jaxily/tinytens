#!/usr/bin/env python3
# Sample EngineCore CPU% (container), k10temp Tctl, and MemAvailable while a marker file exists.
import os, sys, time, json, subprocess
out, marker = sys.argv[1], sys.argv[2]
def eng_pids():
    pids=[]
    for p in os.listdir('/proc'):
        if not p.isdigit(): continue
        try:
            cmd=open(f'/proc/{p}/cmdline','rb').read().replace(b'\0',b' ').decode(errors='ignore')
            cg=open(f'/proc/{p}/cgroup').read()
        except Exception: continue
        if 'EngineCore' in cmd and 'docker' in cg: pids.append(int(p))
    return pids
def cpu(pid):
    f=open(f'/proc/{pid}/stat').read().rsplit(')',1)[1].split()
    return int(f[11])+int(f[12])
HZ=os.sysconf('SC_CLK_TCK')
def temp():
    for h in os.listdir('/sys/class/hwmon'):
        b=f'/sys/class/hwmon/{h}'
        if open(b+'/name').read().strip()=='k10temp':
            return int(open(b+'/temp1_input').read())/1000
def avail():
    for l in open('/proc/meminfo'):
        if l.startswith('MemAvailable'): return int(l.split()[1])//1024
rows=[]
prev=None
while os.path.exists(marker):
    pids=eng_pids()
    now=time.time()
    cur={p:cpu(p) for p in pids}
    if prev is not None:
        dt=now-prev[0]
        d=sum(cur[p]-prev[1].get(p,cur[p]) for p in cur)
        rows.append({"t":round(now,1),"engine_pids":pids,"engine_cpu_pct":round(100*d/HZ/dt,1),"k10temp_c":temp(),"mem_avail_mib":avail()})
    prev=(now,cur)
    time.sleep(2)
json.dump(rows,open(out,'w'),indent=1)
