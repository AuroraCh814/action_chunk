"""Independent Step 12F scalar maps and complete confidence reconstruction."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12e').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
new=load('step12f_confidence_under_audit',ROOT/'statistics/signed_cost_confidence.py')
previous=load('step12f_independent_response_confidence',BASE/'mpc_step12d/validation/audit_statistics.py')
pair=load('step12f_independent_cost_pair',BASE/'mpc_step12e/validation/audit_paired.py')

def independent_cost_maps(model,ctx):
    q=model['q'];h=model['m'];G0=model['G'];U=G0[:,q:];Z=G0[:,:q]
    F=pair.plan(G0,q);A=np.eye(h)+U.T@U;ev,V=np.linalg.eigh(A);C=(V/np.sqrt(ev))@V.T
    v=C[:,0];L=model['Sh'][:q,:q];W=np.linalg.solve(L,ctx['gradient'][:,None])
    maps={'q':np.zeros((h,G0.size)),'x':np.zeros((h,G0.size)),'linear':np.zeros((1,G0.size))}
    for k in range(G0.size):
        T=np.zeros_like(G0);T.flat[k]=1.;E=model['Rh']@T@model['Si']
        Eu=E[:,q:];Ez=E[:,:q]
        Q=(Ez+Eu@F)@L;X=C@(Eu.T@(Z+U@F)@L+U.T@Q)
        maps['q'][:,k]=(Q@W).ravel();maps['x'][:,k]=(X@W).ravel();maps['linear'][0,k]=float((-v@X@W).item())
    return maps,W

def cost_from_audited_response(model,N,delta,ctx):
    ans=previous.independent_confidence(model,N,delta)
    group=ans['groups'];pop=model['pop'];margin=pop['B2']-pop['U']
    out={k:ans[k] for k in ['N','union_count','gram_radius','score_radius','forcing_bound','loop_bound'] if k in ans}
    out.update(scalar_score=group['cost:linear']['score_radius'],scalar_gram=group['cost:linear']['gram_correction'],
               total=None,ratio=None,certified=False,reason='gram_gate')
    if ans['gram_radius']>=1:return out
    norms={k:r['score_radius']+r['gram_correction'] for k,r in group.items()}
    b,s,l,a=(norms[k] for k in ['b','s','l','a']);opts=[model['geometry']['A_norm']]
    if s<1:opts.append(1/(1-s))
    if b<1:opts.append(1/(1-b)**2)
    mu=min(opts);qq=norms['cost:q'];xx=norms['cost:x']
    planner=a*qq+(l+b*a)*mu*(xx+b*qq)
    eta=ans['loop_bound'];forcing=ans['forcing_bound'];out.update(planner=planner,reason='loop_gate')
    if eta>=1:return out
    Sigma=ctx['Sigma'];w=ctx['w'];D0=float((ctx['S']*ctx['c']@Sigma@ctx['c'].T).item())
    sigma=float(np.sqrt((w@Sigma@w.T).item()));chi=min(sigma,pop['kappa']*np.sqrt(D0));amp=forcing/(1-eta)
    cross=2*chi*eta*amp;energy=pop['kappa']**2*amp*amp
    total=out['scalar_score']+out['scalar_gram']+planner+cross+energy
    out.update(cost_cross=cross,cost_energy=energy,total=total,ratio=total/margin,
               penalty_upper=pop['U']+total,certified=bool(total<margin),reason=None,
               chi=chi,sigma_w=sigma,D0=D0)
    return out

def main():
    results=json.loads((ROOT/'statistics/signed_cost_confidence_results.json').read_text())
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={c['name']:c for c in pair.core.plants()};rng=np.random.default_rng(2026102832)
    errors={};fail=[];records=[];selectors_checked=variance_checked=dense_checked=0
    def compare(label,a,b,tol=1e-8):
        aa=np.asarray(a);bb=np.asarray(b);err=float(np.max(abs(aa-bb)))
        errors[label]=max(errors.get(label,0.),err)
        if err>tol*max(1.,float(np.max(abs(aa))),float(np.max(abs(bb)))):fail.append(dict(kind=label,error=err))
    for r in results:
        name,p=r['plant'],r['p'];pop=pops[f'{name}_p{p}'];model=new.build(configs[name],p,pop)
        ctx=pair.context(configs[name],p,pop);maps,W=independent_cost_maps(model,ctx)
        compare('cost_weight',W,r['W_cost']);compare('action_gradient',ctx['gradient'],np.array(r['action_gradient']).ravel())
        compare('scalar_map',maps['linear'],r['J_cost'])
        groups=model['groups'];dim=model['d']+model['m'];selectors=[];parts=[]
        for label,J in maps.items():
            g=groups['cost:'+label];compare('cost_'+label+'_map',J,g['J'])
            O=g['rotation'];compare('full_rotation',O.T@O,np.eye(len(O)))
            V=rng.normal(size=(13,dim));CN=V[:,model['d']:].T@V[:,:model['d']]/len(V)
            expected=O.T@J@CN.ravel()
            for j,B in enumerate(g['selectors']):
                score=np.einsum('ni,ij,nj->',V,B,V)/len(V)
                compare('pointwise_cost_score',score,expected[j]);selectors.append(B);parts.append(g['parts'][j]);selectors_checked+=1
        model['_audit_covs']=[model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T for k in range(model['base'])]
        model['_audit_sums']={}
        for N in [5,17,64]:
            direct=previous.old_audit.direct_lag_variances(model,selectors,N)
            ref=np.array([new.st.variance_from_parts(model,v,N) for v in parts])
            compare('cost_finite_lag_variance',direct,ref);variance_checked+=len(parts)
        for N in [5,17]:
            stack=np.block([[model['transform']@new.st.raw_cov(model['config'],model['items'],j-i)@model['transform'].T for j in range(N)] for i in range(N)])
            for j in [0,9,10,19,20]:
                B=np.kron(np.eye(N),selectors[j])/N
                value=2*np.trace(B@stack@B@stack)
                compare('cost_dense_stack_variance',value,new.st.variance_from_parts(model,parts[j],N));dense_checked+=1
        expected_count=r['previous_union_count']+2*model['m']+1
        compare('joint_selector_count',model['union_count'],expected_count)
        checks=[]
        candidate=r['candidate']['N']
        Ns=sorted(set([8192 if p==4 else 8191,r['checked_sufficient_window_count'],candidate,candidate-1,r['original_step12d_checked_count']]))
        for N in Ns:
            a=cost_from_audited_response(model,N,r['delta'],ctx);b=new.confidence(model,N,r['delta'],details=False)
            pairs=[('gram_radius','gram_radius'),('score_radius','score_radius'),('scalar_score','scalar_score_bound'),('scalar_gram','scalar_gram_correction'),
                   ('forcing_bound','forcing_bound'),('loop_bound','loop_bound'),('planner','planner_remainder'),
                   ('cost_cross','cost_cross_remainder'),('cost_energy','cost_energy_remainder'),('total','total_allowance'),('ratio','criterion_ratio'),('penalty_upper','decision_penalty_upper')]
            for ka,kb in pairs:
                if a.get(ka) is not None:compare('confidence_'+ka,a[ka],b[kb])
                elif b.get(kb) is not None and ka not in ['forcing_bound','loop_bound']:fail.append(dict(kind='gate_mismatch',field=ka,N=N))
            if a['certified']!=b['certified']:fail.append(dict(kind='certificate_mismatch',N=N))
            checks.append(a)
        final=next(v for v in checks if v['N']==r['checked_sufficient_window_count'])
        if not final['certified']:fail.append(dict(kind='checked_count_failed',plant=name))
        records.append(dict(plant=name,p=p,joint_selector_count=model['union_count'],checks=checks))
        print(name,'joint signed cost confidence audit complete',flush=True)
    report=dict(new_projected_selectors_checked=selectors_checked,new_finite_lag_variances_checked=variance_checked,
                new_dense_stack_variances_checked=dense_checked,confidence_reconstructions=sum(len(r['checks']) for r in records),
                maximum_absolute_differences=errors,records=records,failures=fail)
    (HERE/'statistical_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))

if __name__=='__main__':main()
