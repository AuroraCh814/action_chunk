"""Independent history-event, signed-score variance and bound reconstruction.

Retains failed gates and checks the raw-prefix window convention. Gaussian
variances use direct covariance lags and binary matrix sums, not the production
resolvent assembly. The full bound is independently composed for fixed selected
histories; all recorded rows receive metadata and arithmetic checks.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12f').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
new=load('step12g_history_statistics_under_audit',ROOT/'statistics/history_confidence.py')
old=load('step12g_independent_variance',BASE/'mpc_step12c/validation/audit_statistics.py')
maps=load('step12g_independent_scalar_maps',BASE/'mpc_step12f/validation/audit_statistics.py')
pair=maps.pair

def full_confidence(model,N,delta):
    # The older independent audit constructs every selector radius directly.
    a=old.independent_confidence(model,N,delta);groups=a['groups'];pop=model['pop']
    result=dict(gram_radius=a['gram_radius'],score_radius=a['score_radius'],union_count=a['count'],
        scalar_score_bound=groups['cost:linear']['score_radius'],scalar_gram_correction=groups['cost:linear']['gram_correction'],
        forcing_bound=None,loop_bound=None,planner_remainder=None,cost_cross_remainder=None,cost_energy_remainder=None,
        total_allowance=None,decision_penalty_upper=None,certificate=False,stability_certified=False)
    if a['gram_radius']>=1:return result
    norms={key:v['score_radius']+v['gram_correction'] for key,v in groups.items()}
    b,s,l,dv=[norms[k] for k in ['b','s','l','a']];opts=[model['geometry']['A_norm']]
    if s<1:opts.append(1/(1-s))
    if b<1:opts.append(1/(1-b)**2)
    mu=min(opts)
    def proj(prefix):
        q,x,j=[norms[prefix+k] for k in ['q','x','linear']]
        rem=dv*q+(l+b*dv)*mu*(x+b*q)
        return j+rem,rem
    gain,_=proj('');forcing,_=proj('forcing:');_,planner=proj('cost:')
    weights=model['response_weights'];loop=sum(proj(f'impulse_{i:03d}:')[0] for i in range(weights['impulse_count']))+weights['tail_beta']*gain
    forcing=min(forcing,pop['nu']*gain);loop=min(loop,pop['beta']*gain)
    result.update(forcing_bound=forcing,loop_bound=loop,planner_remainder=planner)
    if loop>=1:return result
    ctx=pair.context(model['config'],model['p'],pop)
    Sigma,w,c,S=ctx['Sigma'],ctx['w'],ctx['c'],ctx['S'];D0=float((S*c@Sigma@c.T).item())
    chi=min(float(np.sqrt((w@Sigma@w.T).item())),pop['kappa']*np.sqrt(D0))
    cross=2*chi*loop*forcing/(1-loop);energy=pop['kappa']**2*forcing**2/(1-loop)**2
    total=result['scalar_score_bound']+result['scalar_gram_correction']+planner+cross+energy
    result.update(cost_cross_remainder=cross,cost_energy_remainder=energy,total_allowance=total,
        decision_penalty_upper=pop['U']+total,certificate=bool(pop['U']+total<pop['B2']),stability_certified=True)
    return result

def main():
    records=json.loads((ROOT/'statistics/history_confidence_results.json').read_text())
    anatomy=json.loads((ROOT/'statistics/history_anatomy.json').read_text())
    pops=json.loads((ROOT/'population/population_constants.json').read_text())
    configs={c['name']:c for c in new.st.core.plants()};fail=[];errors={};rows=[]
    by={(r['plant'],r['p'],r['raw_budget_label']):r for r in records}
    def check(name,a,b,tol=1e-8):
        aa=np.asarray(a,float);bb=np.asarray(b,float);err=float(np.max(abs(aa-bb)));errors[name]=max(errors.get(name,0.),err)
        if err>tol*max(1.,float(np.max(abs(bb)))):fail.append(dict(kind=name,error=err))
    for r in records:
        N=r['raw_budget_label']+4-r['p']
        if N!=r['N'] or N!=r['n_windows']:fail.append(dict(kind='raw_prefix_window_count',row=[r['plant'],r['p'],r['raw_budget_label']]))
        check('history_delta',r['delta'],.05/8,tol=0)
        if r['gram_radius']>=1 and r['total_allowance'] is not None:fail.append(dict(kind='gram_gate_arithmetic'))
        if r['loop_bound'] is not None and r['loop_bound']>=1 and r['total_allowance'] is not None:fail.append(dict(kind='loop_gate_arithmetic'))
        if r['total_allowance'] is not None:
            terms=[r[k] for k in ['scalar_score_bound','scalar_gram_correction','planner_remainder','cost_cross_remainder','cost_energy_remainder']]
            check('complete_allowance_arithmetic',sum(terms),r['total_allowance'])
            check('complete_penalty_arithmetic',r['U']+sum(terms),r['decision_penalty_upper'])
            if r['certificate']!=bool(r['U']+sum(terms)<r['B2']):fail.append(dict(kind='certificate_arithmetic'))
        elif r['certificate']:fail.append(dict(kind='unavailable_certificate'))
    expected={(name,p,B) for name in configs if name in ['coupled_a0.85_v1','coupled_a0.85_v10'] for p in range(1,9) for B in [8192,380000,1620000]}
    if set(by)!=expected:fail.append(dict(kind='prespecified_case_set'))
    rng=np.random.default_rng(2026102842);nselector=nlag=ndense=nfull=0
    for r in anatomy:
        name,p=r['plant'],r['p'];pop=pops[f'{name}_p{p}'];model=new.build(configs[name],p,pop)
        ctx=pair.context(configs[name],p,pop);fixed,W=maps.independent_cost_maps(model,ctx)
        model['_audit_covs']=[model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T for k in range(model['base'])];model['_audit_sums']={}
        for label,J in fixed.items():check('cost_map_'+label,J,model['groups']['cost:'+label]['J'])
        d,m=model['d'],model['m'];M=d*(d+1)//2+d*m+sum(len(g['selectors']) for g in model['groups'].values())
        check('joint_selector_count',M,r['union_count'],tol=0)
        check('history_event_log',np.log(2*M/(.05/8)),r['tail_log'])
        if len([x for x in anatomy if x['plant']==name])*.05/8>.05+1e-15:fail.append(dict(kind='history_union_probability'))
        # Every newly introduced cost selector is checked at finite lag lengths.
        selectors=[];parts=[]
        for label,J in fixed.items():
            g=model['groups']['cost:'+label];rot=g['rotation'];check('orthogonal_cost_rotation',rot.T@rot,np.eye(len(rot)))
            V=rng.normal(size=(11,d+m));CN=V[:,d:].T@V[:,:d]/len(V);expected_score=rot.T@J@CN.ravel()
            for i,B in enumerate(g['selectors']):
                check('pointwise_scalar_selector',np.einsum('ni,ij,nj->',V,B,V)/len(V),expected_score[i])
                selectors.append(B);parts.append(g['parts'][i]);nselector+=1
        for N in [5,17,64]:
            direct=old.direct_lag_variances(model,selectors,N)
            computed=np.array([new.st.variance_from_parts(model,x,N) for x in parts])
            check('finite_lag_cost_variance',direct,computed);nlag+=len(selectors)
        N=5;stack=np.block([[model['transform']@new.st.raw_cov(model['config'],model['items'],j-i)@model['transform'].T for j in range(N)] for i in range(N)])
        for i in [0,10,20]:
            B=np.kron(np.eye(N),selectors[i])/N;value=2*np.trace(B@stack@B@stack)
            check('dense_cost_variance',value,new.st.variance_from_parts(model,parts[i],N));ndense+=1
        # Independent absolutely convergent lag sum for the scalar long-run variance.
        B=selectors[-1];lrv=2*np.trace(B@B)
        for k in range(1,512):
            cov=model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T
            lrv+=4*np.trace(B@cov@B@cov.T)
        check('scalar_long_run_variance',lrv,r['cost_score_long_run_variance'])
        # Exact finite-N score covariance bound, without independence among coordinates.
        finite=[]
        jnorm=float(np.linalg.norm(W));linear=model['groups']['linear'];jcost=model['groups']['cost:linear']
        for N in [17,8192+4-p]:
            action_trace=sum(old.independent_variance(model,B,N) for B in linear['selectors'])
            scalar_variance=old.independent_variance(model,jcost['selectors'][0],N)
            first=jnorm**2*action_trace;second=4*pop['kappa']**2*r['D0']*pop['nu']**2*action_trace
            if scalar_variance>first+1e-9 or first>second+1e-9:fail.append(dict(kind='finite_variance_sensitivity_bridge',plant=name,p=p,N=N))
            finite.append(dict(N=N,scalar_variance=scalar_variance,gradient_variance_upper=first,memory_variance_upper=second))
        confidence=[]
        if p in [3,7,8]:
            for rawB in [8192,380000,1620000]:
                prod=by[name,p,rawB];value=full_confidence(model,prod['N'],.05/8)
                for k,v in value.items():
                    if isinstance(v,bool):
                        if v!=prod[k]:fail.append(dict(kind='full_'+k,plant=name,p=p,B=rawB))
                    elif v is None:
                        if prod.get(k) is not None:fail.append(dict(kind='full_gate_'+k,plant=name,p=p,B=rawB))
                    else:check('full_'+k,v,prod[k])
                confidence.append(dict(raw_budget_label=rawB,**value));nfull+=1
        rows.append(dict(plant=name,p=p,selector_count=M,scalar_long_run_variance=lrv,
            finite_variance_bridge=finite,independent_confidence=confidence))
        print(name,p,'independent statistical history audit complete',flush=True)
    output=dict(record_arithmetic_checks=len(records),histories_checked=len(anatomy),new_cost_selectors_checked=nselector,
        finite_lag_variances_checked=nlag,dense_variances_checked=ndense,full_confidence_reconstructions=nfull,
        scalar_long_run_variance_checks=len(rows),finite_variance_bridge_checks=2*len(rows),
        maximum_absolute_differences=errors,rows=rows,failures=fail,
        scope='Joint95 across eight prespecified histories for each fixed plant and raw budget separately; no training experiments or empirical coverage claim.')
    (HERE/'statistics_checks.json').write_text(json.dumps(output,indent=2))
    print(json.dumps({k:v for k,v in output.items() if k!='rows'},indent=2))
    if fail:raise AssertionError(fail)

if __name__=='__main__':main()
