"""Evaluate the complete deterministic signed bound on preserved full fits."""
from pathlib import Path
import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[name]='1'
import importlib.util,hashlib,json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod
sc=load('step12f_signed_control',HERE/'signed_cost_bound.py')
rc=load('step12f_preserved_response',BASE/'mpc_step12d/statistics/response_confidence.py')
norm=lambda x:float(np.linalg.norm(x))
op=lambda x:float(np.linalg.norm(x,2))
scalar=lambda x:float(np.asarray(x).item())
sym=lambda x:(x+x.T)/2
def key(r):return tuple(r[k] for k in ('scope','plant','p','N','rep','source_index'))
def desc(x):
    x=np.array([v for v in x if v is not None],float)
    if len(x)==0:return dict(n=0)
    return dict(n=len(x),median=float(np.median(x)),q10=float(np.quantile(x,.1)),q90=float(np.quantile(x,.9)),maximum=float(max(x)))

def exact_response(df,model,pop):
    a=float(np.sqrt(max(0.,scalar(df@np.asarray(pop['Sigma_z'])@df.T))))
    L=model['Sh'][:model['q'],:model['q']];delta=norm(df@L)
    l1=float(np.sum(abs(np.asarray(pop['impulse_z'])@df.ravel()))+pop['tail']['beta_tail']*delta)
    eta=min(l1,pop['beta']*delta)
    return a,eta

def projected_response(T,model,pop):
    vals=sc.rg.old.projected_quantities(T,model['planner_constants'],model['Rh'])
    shared={k:norm(vals[k]) for k in ('b','s','l','a')}
    def bound(W):
        projected={k:norm(vals[k]@W) for k in ('q','x','linear')}
        return sc.rg.right_bound(shared,projected,model['geometry']['A_norm'])
    full=bound(np.eye(model['q']))
    weights=model['response_weights'];forcing=bound(weights['forcing'])
    impulses=[bound(W)['bound'] for W in weights['impulses']]
    response=sc.rg.response_bound(forcing['bound'],impulses,full['bound'],weights,pop)
    return response

def evaluate(Ghat,Cscore,A,model,pop,c,previous=None,actual=None):
    q=model['q'];T=model['Ri']@(Ghat-model['G'])@model['Sh']
    Fhat=rc.st.core.planner(Ghat,q);F0=rc.st.core.planner(model['G'],q);df=Fhat[:1]-F0[:1]
    linear_action=scalar(c['action_gradient']@df.T)
    linear_predictor=scalar(c['J_cost']@T.ravel())
    plan=sc.realized_scalar_planner(T,model,c)
    a,eta=exact_response(df,model,pop)
    response=projected_response(T,model,pop) if previous is None else previous
    ap=response['forcing_bound'];ep=response['loop_bound']
    rex=sc.cost_remainder(a,eta,c);rproj=sc.cost_remainder(ap,ep,c)
    if actual is None:actual=rc.st.core.stationary(model['config'],Fhat,model['p'],1,o=rc.st.core.oracle(model['config']))
    stable=bool(actual['stable']);change=float(actual['D']-c['D0']) if stable else None
    actual_cost_remainder=change-linear_action if stable else None
    out=dict(actual=actual,stable=stable,actual_cost_change=change,linear_action=linear_action,
        linear_predictor=linear_predictor,actual_planner_remainder=linear_action-linear_predictor,
        planner_remainder_bound=plan['bound']['remainder'],planner_map_identity_error=plan['map_identity_error'],
        planner_direct_identity_error=abs(plan['linear_action']-linear_action),
        planner_remainder_slack=plan['bound']['remainder']-abs(linear_action-linear_predictor),
        exact_forcing=a,exact_loop_upper=eta,projected_forcing=ap,projected_loop_upper=ep,
        exact_cost_remainder_bound=rex,projected_cost_remainder_bound=rproj,
        actual_cost_remainder=actual_cost_remainder,
        exact_cost_remainder_slack=rex['total']-abs(actual_cost_remainder) if stable and rex['valid'] else None,
        projected_cost_remainder_slack=rproj['total']-abs(actual_cost_remainder) if stable and rproj['valid'] else None)
    action_bound=sc.complete_bound(linear_action,0.,0.,a,eta,c)
    out['exact_action_certificate']=action_bound
    out['exact_action_upper_slack']=action_bound['cost_gap_upper']-change if action_bound['valid'] and stable else None
    if Cscore is None:return out
    score=scalar(c['J_cost']@Cscore.ravel())
    gram_signed=scalar(c['J_cost']@(T-Cscore).ravel());rho=op(A);beta=norm(Cscore)
    gram_bound=c['cost_map_norm']*beta*rho/(1-rho) if rho<1 else None
    exact_corr=sc.complete_bound(score,abs(gram_signed),plan['bound']['remainder'],ap,ep,c)
    global_corr=sc.complete_bound(score,gram_bound,plan['bound']['remainder'],ap,ep,c) if gram_bound is not None else None
    out.update(score=score,gram_signed=gram_signed,gram_norm=rho,score_fro=beta,
       gram_global_bound=gram_bound,gram_global_slack=gram_bound-abs(gram_signed) if gram_bound is not None else None,
       scalar_ols_identity_error=abs(linear_predictor-score-gram_signed),
       matrix_ols_identity_error=float(np.max(abs(T-Cscore@np.linalg.inv(np.eye(len(A))+A)))),
       exact_gram_projected_certificate=exact_corr,global_gram_projected_certificate=global_corr,
       exact_gram_upper_slack=exact_corr['cost_gap_upper']-change if exact_corr['valid'] and stable else None,
       global_gram_upper_slack=global_corr['cost_gap_upper']-change if global_corr is not None and global_corr['valid'] and stable else None)
    return out

def main():
    records=[json.loads(s) for s in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    previous={key(r):r for r in json.loads((BASE/'mpc_step12d/validation/learned_response_checks.json').read_text())}
    configs={r['name']:r for r in rc.st.core.plants()}
    with np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz') as z:primary={k:z[k] for k in ('scatter','G_repair')}
    with np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz') as z:supp={k:z[k] for k in ('scatter','G5')}
    raw=[];groups=[];constants=[];perturbations=[];failures=[]
    rng=np.random.default_rng(2026102816)
    def inspect(z,label):
        for n in ['planner_map_identity_error','planner_direct_identity_error','scalar_ols_identity_error','matrix_ols_identity_error']:
            if z.get(n,0)>1e-8:failures.append(dict(label=label,kind=n,value=z[n]))
        for n in ['planner_remainder_slack','exact_cost_remainder_slack','projected_cost_remainder_slack','exact_action_upper_slack','gram_global_slack','exact_gram_upper_slack','global_gram_upper_slack']:
            if z.get(n) is not None and z[n]<-1e-8:failures.append(dict(label=label,kind=n,value=z[n]))
        for n in ['exact_action_certificate','exact_gram_projected_certificate','global_gram_projected_certificate']:
            b=z.get(n)
            if b is not None and b['certificate'] and not(z['stable'] and z['actual']['D']<pop['B2']):failures.append(dict(label=label,kind='certificate_contradiction',route=n))
    for plant,p,scope in [('coupled_a0.85_v1',4,'primary_saved_p4'),('coupled_a0.85_v10',5,'supplement_matched_p5')]:
        pop=pops[f'{plant}_p{p}'];model=rc.build(configs[plant],p,pop);c=sc.build_cost_geometry(model,pop)
        constants.append(dict(plant=plant,p=p,**{k:c[k] for k in ['D0','U','B2','certified_margin','actual_population_margin','sigma_w','chi','chi_adjoint','chi_response','chi_source','kappa','r','cost_map_norm','scalar_weight_norm','adjoint_residual']},
            action_gradient=c['action_gradient'].ravel().tolist(),J_cost=c['J_cost'].ravel().tolist(),W_cost=c['W_cost'].ravel().tolist()))
        for budget in [64,256,1024,8192]:
            selected=[r for r in records if r['plant']==plant and r['p']==p and r['scope']==scope and r['N']==budget]
            rr=[]
            for r in selected:
                src=primary if p==4 else supp;G=src['G_repair' if p==4 else 'G5'][r['source_index']]
                scatter=src['scatter'][r['source_index']];N=r['n_windows'];d=model['d']
                cov=model['transform']@(scatter/N)@model['transform'].T
                A=sym(cov[:d,:d])-np.eye(d);C=cov[d:,:d]
                z=evaluate(G,C,A,model,pop,c,previous[key(r)],r['actual'])
                z.update({k:r[k] for k in ('plant','p','N','rep','scope','source_index','n_windows')})
                z['step12d_certificate']=previous[key(r)]['certificate'];inspect(z,key(r));raw.append(z);rr.append(z)
            def count(route):return sum(r.get(route) is not None and r[route]['certificate'] for r in rr)
            group=dict(plant=plant,p=p,budget_label=budget,n_windows=sorted({r['n_windows'] for r in rr}),total=len(rr),unstable=sum(not r['stable'] for r in rr),
               actual_below_threshold=sum(r['stable'] and r['actual']['D']<pop['B2'] for r in rr),
               step12d_certificate=sum(r['step12d_certificate'] for r in rr),
               exact_action_certificate=count('exact_action_certificate'),
               exact_gram_projected_certificate=count('exact_gram_projected_certificate'),
               global_gram_projected_certificate=count('global_gram_projected_certificate'),
               observed_gram_gate=sum(r['gram_norm']<1 for r in rr),projected_loop_gate=sum(r['projected_loop_upper']<1 for r in rr),
               diagnostics={n:desc([r.get(n) for r in rr]) for n in ['score','gram_signed','gram_global_bound','actual_planner_remainder','planner_remainder_bound','actual_cost_remainder','actual_cost_change']})
            for name in ['exact_gram_projected_certificate','global_gram_projected_certificate']:
                valid=[r[name] for r in rr if r.get(name) is not None and r[name]['valid']]
                group[name+'_finite_count']=len(valid)
                group[name+'_finite_components']={k:desc([r[k] for r in valid]) for k in ['score_upper','gram_remainder','planner_remainder','cost_gap_upper']}
                group[name+'_finite_components']['cost_remainder']=desc([r['cost_remainder']['total'] for r in valid])
            groups.append(group)
            print(plant,p,budget,'certificates',group['exact_action_certificate'],group['exact_gram_projected_certificate'],group['global_gram_projected_certificate'],flush=True)
        # Controlled finite predictor perturbations; this is not new training.
        for radius in [1e-6,.001,.01,.05,.2,.5,1.]:
            directions=[]
            for i in range(8):
                T=rng.normal(size=model['G'].shape);directions.append(T/norm(T))
            jc=c['J_cost'].reshape(model['G'].shape);directions.extend([jc/norm(jc),-jc/norm(jc)])
            for i,direction in enumerate(directions):
                T=radius*direction;G=model['G']+model['Rh']@T@model['Si']
                z=evaluate(G,None,None,model,pop,c);z.update(plant=plant,p=p,radius=radius,direction=i)
                inspect(z,f'perturbation_{plant}_{radius}_{i}');perturbations.append(z)
    def jd(x):
        if isinstance(x,np.generic):return x.item()
        if isinstance(x,np.ndarray):return x.tolist()
        raise TypeError(type(x).__name__)
    (HERE/'signed_cost_rows.jsonl').write_text(''.join(json.dumps(z,separators=(',',':'),default=jd)+'\n' for z in raw))
    (HERE/'controlled_perturbations.json').write_text(json.dumps(perturbations,separators=(',',':'),default=jd))
    summary=dict(saved_fits=len(raw),saved_unstable=sum(not r['stable'] for r in raw),controlled_perturbations=len(perturbations),
                 groups=groups,failures=failures,constants=constants,
                 maximum_planner_identity_error=max(r['planner_direct_identity_error'] for r in raw+perturbations),
                 minimum_raw_planner_slack=min(r['planner_remainder_slack'] for r in raw+perturbations),
                 minimum_raw_cost_slack=min(r['exact_cost_remainder_slack'] for r in raw+perturbations if r['exact_cost_remainder_slack'] is not None),
                 interpretation='Known-population deterministic complete signed bounds on unchanged saved fits. Signed score, Gram correction, planner remainder, and finite cost remainder are all retained. No confidence coverage or new training claim.')
    (HERE/'signed_cost_summary.json').write_text(json.dumps(summary,indent=2,default=jd))
    overlap=[]
    for group in groups:
        rr=[z for z in raw if z['plant']==group['plant'] and z['p']==group['p'] and z['N']==group['budget_label']]
        def fresh(z):return bool(z['global_gram_projected_certificate'] and z['global_gram_projected_certificate']['certificate'])
        overlap.append(dict(plant=group['plant'],p=group['p'],budget_label=group['budget_label'],count=len(rr),
            both=sum(z['step12d_certificate'] and fresh(z) for z in rr),
            old_only=sum(z['step12d_certificate'] and not fresh(z) for z in rr),
            new_only=sum(not z['step12d_certificate'] and fresh(z) for z in rr),
            neither=sum(not z['step12d_certificate'] and not fresh(z) for z in rr)))
    (HERE/'certificate_overlap.json').write_text(json.dumps(dict(groups=overlap,
        interpretation='Paired deterministic overlap on the same existing fits; no universal dominance is asserted.'),indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['groups','constants']},indent=2))

if __name__=='__main__':main()
