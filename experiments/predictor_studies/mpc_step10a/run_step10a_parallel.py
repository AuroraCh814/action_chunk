"""Run independent predetermined repetitions on six processes; merge in order."""
import concurrent.futures as cf
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent

def work(job):
    ci,begin=job;prefix=f'shard_{ci}_{begin:03d}';env=dict(os.environ,OPENBLAS_NUM_THREADS='1',STEP10_CASE=str(ci),STEP10_REP_BEGIN=str(begin),STEP10_REP_END=str(begin+20),STEP10_OUTPUT_PREFIX=prefix)
    with (HERE/(prefix+'.log')).open('w') as f:
        subprocess.run([sys.executable,'-u',str(HERE/'run_step10a_validation.py')],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    return prefix

def main():
    started=time.monotonic();jobs=[(c,b) for c in range(3) for b in range(0,100,20)]
    with cf.ThreadPoolExecutor(max_workers=6) as pool:
        fut={pool.submit(work,j):j for j in jobs}
        for f in cf.as_completed(fut):print('Completed',f.result(),'seconds',round(time.monotonic()-started,1),flush=True)
    fits=[];records=[];arrays={k:[] for k in ['fit_scatter','identification_scatter','G','F']};si=ci=0
    for c,b in jobs:
        prefix=f'shard_{c}_{b:03d}';data=json.loads((HERE/(prefix+'_raw.json')).read_text());npz=np.load(HERE/(prefix+'_sufficient_statistics.npz'));offset=len(fits)
        for f in data['fits']:f['fit_scatter_index']+=si;fits.append(f)
        for r in data['records']:r['fit_index']+=offset;r['identification_scatter_index']+=ci;records.append(r)
        for k in arrays:arrays[k].append(npz[k])
        si+=len(npz['fit_scatter']);ci+=len(npz['identification_scatter']);npz.close()
    raw=dict(protocol=data['protocol'],fits=fits,records=records)
    (HERE/'step10a_raw.json').write_text(json.dumps(raw))
    np.savez_compressed(HERE/'step10a_sufficient_statistics.npz',**{k:np.concatenate(v) for k,v in arrays.items()})
    print(json.dumps(dict(fits=len(fits),comparisons=len(records),seconds=time.monotonic()-started)),flush=True)

if __name__=='__main__':main()
