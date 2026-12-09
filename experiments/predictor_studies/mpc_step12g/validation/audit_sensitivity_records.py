"""Check the final finite and long-run sensitivity fields independently."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
spec=importlib.util.spec_from_file_location('step12g_independent_statistics_tools',HERE/'audit_history_statistics.py')
a=importlib.util.module_from_spec(spec);spec.loader.exec_module(a)

def main():
    rows=json.loads((ROOT/'statistics/history_confidence_results.json').read_text())
    anatomy=json.loads((ROOT/'statistics/history_anatomy.json').read_text())
    pops=json.loads((ROOT/'population/population_constants.json').read_text());configs={c['name']:c for c in a.new.st.core.plants()}
    errors={};fails=[];out=[]
    def check(key,x,y):
        err=abs(float(x)-float(y));errors[key]=max(errors.get(key,0.),err)
        if err>1e-8*max(1.,abs(float(y))):fails.append(dict(kind=key,error=err))
    for r in anatomy:
        name,p=r['plant'],r['p'];pop=pops[f'{name}_p{p}'];model=a.new.build(configs[name],p,pop)
        model['_audit_covs']=[model['transform']@a.new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T for k in range(model['base'])];model['_audit_sums']={}
        B=np.stack(model['groups']['linear']['selectors']);cost=model['groups']['cost:linear']['selectors'][0]
        # Orthogonal rotation preserves the trace of action-score covariance.
        lrv=2*np.einsum('aij,aji->',B,B)
        for k in range(1,512):
            lam=model['transform']@a.new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T
            lrv+=4*np.einsum('aij,aji->',B@lam,B@lam.T)
        W=np.asarray(model['cost_geometry']['W_cost']);wn=float(np.linalg.norm(W))
        first=wn**2*lrv;memory=4*pop['kappa']**2*r['D0']*pop['nu']**2*lrv
        check('action_lrv_trace',lrv,r['action_score_long_run_variance_trace'])
        check('lrv_gradient_bound',first,r['scalar_lrv_gradient_trace_upper'])
        check('lrv_memory_bound',memory,r['scalar_lrv_memory_response_upper'])
        check('normalized_gradient_upper',2*pop['kappa']*np.sqrt(r['D0'])*pop['nu'],r['normalized_action_gradient_upper'])
        finite=[]
        for z in rows:
            if (z['plant'],z['p'])!=(name,p):continue
            N=z['N'];tr=sum(a.old.independent_variance(model,b,N) for b in B);v=a.old.independent_variance(model,cost,N)
            values={'exact_action_score_variance_trace':tr,'exact_scalar_score_variance':v,
                'scalar_variance_gradient_upper':wn**2*tr,
                'scalar_variance_memory_response_upper':4*pop['kappa']**2*r['D0']*pop['nu']**2*tr}
            for key,value in values.items():check(key,value,z[key])
            if v>values['scalar_variance_gradient_upper']+1e-9 or values['scalar_variance_gradient_upper']>values['scalar_variance_memory_response_upper']+1e-9:
                fails.append(dict(kind='finite_variance_inequality',plant=name,p=p,N=N))
            finite.append(dict(N=N,**values))
        if r['cost_score_long_run_variance']>first+1e-9 or first>memory+1e-9:fails.append(dict(kind='lrv_variance_inequality',plant=name,p=p))
        out.append(dict(plant=name,p=p,action_long_run_variance_trace=lrv,gradient_upper=first,memory_upper=memory,finite=finite))
        print(name,p,'final sensitivity fields checked',flush=True)
    result=dict(histories_checked=len(out),finite_variance_reconstructions=sum(len(x['finite']) for x in out),
        long_run_action_trace_checks=len(out),maximum_absolute_differences=errors,rows=out,failures=fails,
        numerical_scope='Direct512lag validation of stable Gaussian long-run covariance, not interval arithmetic. Finite variances use independent binary geometric sums.')
    (HERE/'sensitivity_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps({k:v for k,v in result.items() if k!='rows'},indent=2))
    if fails:raise AssertionError(fails)

if __name__=='__main__':main()
