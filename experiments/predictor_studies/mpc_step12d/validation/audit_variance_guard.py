"""Expose raw variance values before the production roundoff guard."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('response_stats_guard_audit',ROOT/'statistics/response_confidence.py')
new=importlib.util.module_from_spec(spec);spec.loader.exec_module(new)
BASE=ROOT/'baseline'
if not BASE.exists():BASE=ROOT.parent

def raw_variances(model,N):
    a=model['variance_arrays'];base=model['base']
    value=N*a['t0'].copy();stop=min(N,base)
    if stop>1:value+=2*a['head'][:,:stop-1]@np.arange(N-1,N-stop,-1)
    D=N-base
    if D>0:
        K=model['Kk'];R=model['resolvent'];I=np.eye(len(K))
        weighted=(D*I-(D+1)*K+np.linalg.matrix_power(K,D+1))@R@R
        value+=2*np.einsum('ni,ij,nj->n',a['x'],weighted,a['y'])
    return 2*value/N**2

def main():
    records=json.loads((ROOT/'statistics/response_confidence_results.json').read_text())
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={x['name']:x for x in new.st.core.plants()};out=[];fail=[]
    for r in records:
        name,p=r['plant'],r['p'];model=new.build(configs[name],p,pops[f'{name}_p{p}'])
        Ns=sorted({1,5,17,64,8191,8192,r['checked_sufficient_window_count'],r['candidate']['N'],r['uniform_on_expanded_event_candidate']['N']})
        for N in Ns:
            raw=raw_variances(model,N);negative=raw[raw<0]
            row=dict(plant=name,p=p,N=N,selector_count=len(raw),minimum_raw_variance=float(min(raw)),negative_count=len(negative),largest_negative_magnitude=float(max(-negative)) if len(negative) else 0.,guard_change=float(np.max(abs(raw-new.variances(model,N)))))
            out.append(row)
            if len(negative):fail.append(row)
    result=dict(records=out,failures=fail,interpretation='All selected raw variances are audited before maximum(0); floating-point calculations, not formal interval certification.')
    (HERE/'variance_guard_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(dict(records=len(out),negative_entries=sum(r['negative_count'] for r in out),failures=len(fail))))
if __name__=='__main__':main()
