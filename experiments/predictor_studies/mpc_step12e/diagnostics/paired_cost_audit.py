"""Step 12E: deterministic conservatism audit on unchanged saved fits.

Common-noise pairing and the signed advantage identity reuse the project’s
exact Lyapunov cost framework. No diagnostic here is a statistical certificate.
"""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import hashlib
import importlib.util
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists(): BASE=ROOT.parent

def load(name,path):
    s=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m

core=load('step12e_frozen_core',BASE/'mpc_step11/experiment/step11_core.py')
CASE_SPECS=[('primary_saved_p4','coupled_a0.85_v1',4),
            ('supplement_matched_p5','coupled_a0.85_v10',5)]
STAGES=['actual','cross_triangle','transfer_norm','small_gain','population_bound','projected_planner']
LOSS_NAMES=['cross_triangle','transfer_norm','small_gain','population_bound','projected_planner']

def scalar(x):return float(np.asarray(x).item())
def json_default(x):
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,np.ndarray):return x.tolist()
    raise TypeError(type(x).__name__)
def sym(x):return (x+x.T)/2
def norm(x):return float(np.linalg.norm(x))
def key(r):return (r['scope'],r['plant'],r['p'],r['N'],r['rep'],r['source_index'])

def population_context(config,p,pop):
    M=np.asarray(pop['M']);b=np.asarray(pop['b']);Z=np.asarray(pop['Z'])
    Sigma=np.asarray(pop['Sigma']);c=np.asarray(pop['c']);S=pop['S']
    Xi=core.augmented(config,p,include_oracle=True,o=core.oracle(config))['Xi']
    P=sym(solve_discrete_lyapunov(M.T,S*c.T@c))
    w=S*c+b.T@P@M;r=S+scalar(b.T@P@b)
    D0=S*scalar(c@Sigma@c.T)
    G0=np.asarray(pop['population']['G']);F0=np.asarray(pop['population']['F'])
    U0=G0[:,2*p-1:];A0=np.eye(len(U0))+U0.T@U0
    Rh=G0[:,:2*p-1]+U0@F0
    return dict(config=config,p=p,pop=pop,M=M,b=b,Z=Z,Sigma=Sigma,c=c,S=S,Xi=Xi,
                P=P,w=w,r=r,D0=D0,G0=G0,F0=F0,U0=U0,A0=A0,Rh=Rh,
                f_gradient=2*w@Sigma@Z.T)

def evaluate(Ghat,old,previous,ctx):
    pop=ctx['pop'];p=ctx['p'];q=2*p-1
    Fhat=core.planner(Ghat,q);df=Fhat[:1]-ctx['F0'][:1]
    M,b,Z,c,S=ctx['M'],ctx['b'],ctx['Z'],ctx['c'],ctx['S']
    ell=df@Z;Mh=M+b@ell;rho=float(max(abs(np.linalg.eigvals(Mh))))
    D0=ctx['D0'];B2=pop['B2'];U=pop['U'];kappa=pop['kappa']
    forcing=float(np.sqrt(max(0.,scalar(df@np.asarray(pop['Sigma_z'])@df.T))))
    delta=norm(df@np.asarray(pop['L']))
    eta_l1=float(np.sum(abs(np.asarray(pop['impulse_z'])@df.ravel()))+delta*pop['tail']['beta_tail'])
    eta_uniform=pop['beta']*delta;eta=min(eta_l1,eta_uniform)
    Eu=Ghat[:,q:]-ctx['U0'];Ez=Ghat[:,:q]-ctx['G0'][:,:q]
    Q=Ez+Eu@ctx['F0']
    dF1=-np.linalg.solve(ctx['A0'],Eu.T@ctx['Rh']+ctx['U0'].T@Q)
    first_action=scalar(ctx['f_gradient']@df.T)
    first_predictor=scalar(ctx['f_gradient']@dF1[:1].T)
    out={k:old[k] for k in ('plant','p','N','rep','scope','source_index','n_windows')}
    out.update(actual=old['actual'],original_stable=old['actual']['stable'],augmented_rho=rho,
       stable=bool(rho<1),D0=D0,U=U,B2=B2,population_margin=B2-D0,
       forcing=forcing,loop_l1=eta_l1,loop_uniform=eta_uniform,loop_used=eta,
       exact_action_small_gain_valid=eta<1,
       projected_forcing=previous['forcing_bound'],projected_loop=previous['loop_bound'],
       projected_small_gain_valid=previous['loop_bound']<1,
       previous_projected_certificate=previous['certificate'],
       linear_action_cost_change=first_action,linear_predictor_cost_change=first_predictor,
       paired=None,chain=None,losses=None,certificate_stages={k:False for k in STAGES},
       first_blocker='unstable' if rho>=1 else None)
    if rho>=1:return out
    n=len(M);A=np.block([[M,np.zeros_like(M)],[b@ell,Mh]])
    Omega=np.zeros((2*n,2*n));Omega[:n,:n]=ctx['Xi']
    Pi=sym(solve_discrete_lyapunov(A,Omega))
    e0=np.hstack((c,np.zeros_like(c)))
    de=np.hstack((ell,c+ell))
    dr=np.hstack((ell,ell))
    cross=S*scalar(e0@Pi@de.T);energy=S*scalar(de@Pi@de.T)
    dvar=scalar(dr@Pi@dr.T)
    Dhat=S*scalar((e0+de)@Pi@(e0+de).T)
    Csum=np.hstack((np.eye(n),np.eye(n)))
    Sigmahat=sym(Csum@Pi@Csum.T)
    advantage_linear=2*scalar(ctx['w']@Sigmahat@ell.T)
    advantage_quadratic=ctx['r']*scalar(ell@Sigmahat@ell.T)
    first_residual=2*scalar(ctx['w']@(Sigmahat-ctx['Sigma'])@ell.T)+advantage_quadratic
    out['paired']=dict(cross=cross,increment_energy=energy,action_error_energy=dvar,Dhat=Dhat,
      exact_cost_change=Dhat-D0,signed_threshold_gap=Dhat-B2,
      signed_advantage_linear=advantage_linear,signed_advantage_quadratic=advantage_quadratic,
      signed_advantage_gap=advantage_linear+advantage_quadratic,
      finite_action_linearization_residual=first_residual,
      full_predictor_linearization_residual=Dhat-D0-first_predictor,
      cross_correlation=cross/np.sqrt(D0*energy) if D0*energy>0 else None,
      covariance_residual=norm(Pi-A@Pi@A.T-Omega)/max(1.,norm(Pi)),
      paired_identity_error=abs(Dhat-D0-2*cross-energy),
      advantage_identity_error=abs(Dhat-D0-advantage_linear-advantage_quadratic),
      action_linearization_identity_error=abs(Dhat-D0-first_action-first_residual),
      saved_cost_error=abs(Dhat-old['actual']['D']),
      covariance_recovery_error=norm(Sigmahat-Mh@Sigmahat@Mh.T-ctx['Xi'])/max(1.,norm(Sigmahat)))
    q0=np.sqrt(max(0.,energy));q1=kappa*np.sqrt(max(0.,dvar))
    q2=kappa*forcing/(1-eta) if eta<1 else None
    chain=dict(actual=Dhat,cross_triangle=(np.sqrt(D0)+q0)**2,
      transfer_norm=(np.sqrt(D0)+q1)**2,
      small_gain=(np.sqrt(D0)+q2)**2 if q2 is not None else None,
      population_bound=(np.sqrt(U)+q2)**2 if q2 is not None else None,
      projected_planner=previous['decision_penalty_bound'])
    losses={name:chain[name]-chain[STAGES[i]] if chain[name] is not None and chain[STAGES[i]] is not None else None for i,name in enumerate(LOSS_NAMES)}
    out.update(chain=chain,losses=losses,
      certificate_stages={k:chain[k] is not None and chain[k]<B2 for k in STAGES},
      response_energies=dict(actual=np.sqrt(max(0.,energy)),transfer=q1,small_gain=q2))
    if chain['actual']>=B2:out['first_blocker']='actual_cost_above_threshold'
    else:
      for name in STAGES[1:]:
        if chain[name] is None:
          out['first_blocker']=name+'_gate';break
        if chain[name]>=B2:
          out['first_blocker']=name;break
      if out['first_blocker'] is None:out['first_blocker']='none'
    return out

def quantiles(values):
    if not values:return None
    return dict(zip(['q10','median','q90'],map(float,np.quantile(values,[.1,.5,.9]))))

def summarize(rows):
    groups=[]
    for scope,name,p in CASE_SPECS:
      for N in [64,256,1024,8192]:
        rr=[r for r in rows if r['scope']==scope and r['N']==N]
        stable=[r for r in rr if r['stable']]
        finite=[r for r in stable if all(r['chain'][s] is not None for s in STAGES)]
        blockers={k:sum(r['first_blocker']==k for r in rr) for k in sorted({r['first_blocker'] for r in rr})}
        means={k:float(np.mean([r['losses'][k] for r in finite])) if finite else None for k in LOSS_NAMES}
        mean_total=float(np.mean([r['chain']['projected_planner']-r['chain']['actual'] for r in finite])) if finite else None
        g=dict(scope=scope,plant=name,p=p,budget_label=N,
          fitted_window_counts=sorted({r['n_windows'] for r in rr}),count=len(rr),stable=len(stable),
          exact_action_small_gain_valid=sum(r['exact_action_small_gain_valid'] for r in rr),
          projected_small_gain_valid=sum(r['projected_small_gain_valid'] for r in rr),
          stage_certificates={s:sum(r['certificate_stages'][s] for r in rr) for s in STAGES},
          first_blockers=blockers,full_chain_finite_count=len(finite),
          full_chain_finite_subset_mean_losses=means,full_chain_finite_subset_mean_total=mean_total,
          mean_loss_sum_error=abs(sum(means.values())-mean_total) if finite else None,
          stable_cross_negative=sum(r['paired']['cross']<0 for r in stable),
          stable_cross_correlation_quantiles=quantiles([r['paired']['cross_correlation'] for r in stable if r['paired']['cross_correlation'] is not None]),
          stable_signed_cost_change_quantiles=quantiles([r['paired']['exact_cost_change'] for r in stable]),
          stable_signed_threshold_gap_quantiles=quantiles([r['paired']['signed_threshold_gap'] for r in stable]),
          stable_linear_action_error_quantiles=quantiles([abs(r['paired']['finite_action_linearization_residual']) for r in stable]),
          stable_linear_predictor_error_quantiles=quantiles([abs(r['paired']['full_predictor_linearization_residual']) for r in stable]),
          stable_margin_normalized_linear_action_error_quantiles=quantiles([abs(r['paired']['finite_action_linearization_residual'])/r['population_margin'] for r in stable]),
          stable_margin_normalized_linear_predictor_error_quantiles=quantiles([abs(r['paired']['full_predictor_linearization_residual'])/r['population_margin'] for r in stable]))
        for stage in STAGES:
          vals=[r['chain'][stage] for r in stable if r['chain'][stage] is not None]
          g[stage+'_finite_quantiles']=quantiles(vals)
        groups.append(g)
    stable=[r for r in rows if r['stable']]
    return dict(total=len(rows),stable=len(stable),unstable=len(rows)-len(stable),groups=groups,
      maximum_paired_identity_error=max(r['paired']['paired_identity_error'] for r in stable),
      maximum_advantage_identity_error=max(r['paired']['advantage_identity_error'] for r in stable),
      maximum_saved_cost_error=max(r['paired']['saved_cost_error'] for r in stable),
      maximum_covariance_residual=max(r['paired']['covariance_residual'] for r in stable),
      minimum_raw_loss=min(v for r in stable for v in r['losses'].values() if v is not None),
      interpretation='Paired known-population deterministic diagnostics on unchanged saved fits. Finite-subset means telescope on one common subset; separately reported quantiles do not add. No probability coverage or new training claim.')

def main():
    allrows=[json.loads(s) for s in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
    selected=[r for r in allrows if (r['scope'],r['plant'],r['p']) in CASE_SPECS]
    previous={key(r):r for r in json.loads((BASE/'mpc_step12d/validation/learned_response_checks.json').read_text())}
    populations=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={r['name']:r for r in core.plants()}
    cache={(name,p):population_context(configs[name],p,populations[f'{name}_p{p}']) for _,name,p in CASE_SPECS}
    with np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz') as z:primary=z['G_repair']
    with np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz') as z:supplement=z['G5']
    out=[];failures=[]
    for i,r in enumerate(selected):
        Gh=primary[r['source_index']] if r['scope']=='primary_saved_p4' else supplement[r['source_index']]
        a=evaluate(Gh,r,previous[key(r)],cache[r['plant'],r['p']]);out.append(a)
        if a['stable']!=a['original_stable']:failures.append(dict(index=i,kind='stability_mismatch'))
        if a['stable']:
            for k in ['paired_identity_error','advantage_identity_error','saved_cost_error']:
                if a['paired'][k]>1e-8:failures.append(dict(index=i,kind=k,value=a['paired'][k]))
            for k,v in a['losses'].items():
                if v is not None and v < -1e-8:failures.append(dict(index=i,kind='nonmonotone_chain',stage=k,value=v))
            if a['certificate_stages']['projected_planner']!=a['previous_projected_certificate']:failures.append(dict(index=i,kind='projected_certificate_mismatch'))
        if (i+1)%200==0:print('Paired cost audit',i+1,flush=True)
    summary=summarize(out);summary['failures']=failures
    (HERE/'paired_cost_rows.jsonl').write_text(''.join(json.dumps(r,separators=(',',':'),default=json_default)+'\n' for r in out))
    (HERE/'paired_cost_summary.json').write_text(json.dumps(summary,indent=2,default=json_default))
    contexts={f'{name}_p{p}':{k:c[k] for k in ['D0','r']}|dict(f_gradient=c['f_gradient'].ravel().tolist()) for (name,p),c in cache.items()}
    (HERE/'population_cost_geometry.json').write_text(json.dumps(contexts,indent=2))
    print(json.dumps({k:summary[k] for k in summary if k!='groups'},indent=2))

if __name__=='__main__':main()
