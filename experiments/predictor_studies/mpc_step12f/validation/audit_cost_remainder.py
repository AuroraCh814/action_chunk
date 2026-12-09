"""Independent finite cost-remainder check using paired covariance equations."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util,json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12e').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
old=load('step12f_independent_pair',BASE/'mpc_step12e/validation/audit_paired.py')
st=load('step12f_independent_law',BASE/'mpc_step12b/statistics/dependent_gaussian.py')

def scalar(x):return float(np.asarray(x).item())
def evaluate(G,ctx):
    f=old.plan(G,2*ctx['p']-1)[0];df=(f-ctx['f0'])[None,:]
    ell=df@ctx['aug']['Z'];M=ctx['M'];b=ctx['aug']['B'];Mh=M+b@ell
    rho=float(np.max(np.abs(np.linalg.eigvals(Mh))))
    pop=ctx['pop'];cov=np.asarray(pop['Sigma_z']);L=np.asarray(pop['L'])
    a=np.sqrt(max(0.,scalar(df@cov@df.T)))
    delta=np.linalg.norm(df@L)
    eta_l1=float(np.sum(np.abs(np.asarray(pop['impulse_z'])@df.ravel()))+pop['tail']['beta_tail']*delta)
    eta_uniform=pop['beta']*delta;eta=min(eta_l1,eta_uniform)
    sigma=np.sqrt(max(0.,scalar(ctx['w']@ctx['Sigma']@ctx['w'].T)))
    D0_nominal=scalar(ctx['S']*ctx['c']@ctx['Sigma']@ctx['c'].T)
    chi=min(sigma,pop['kappa']*np.sqrt(D0_nominal))
    if eta<1:
        amp=a/(1-eta)
        bound_cross=2*chi*eta*amp;bound_energy=pop['kappa']**2*amp**2
        bound=bound_cross+bound_energy
    else:bound_cross=bound_energy=bound=None
    out=dict(rho=rho,stable=rho<1,forcing=float(a),loop=float(eta),sigma_w=float(sigma),chi=float(chi),
             bound=bound,cross_bound=bound_cross,energy_bound=bound_energy)
    if rho>=1:return out
    Sh=solve_discrete_lyapunov(Mh,ctx['aug']['Xi'],method='direct')
    C01,crossres=old.cross_covariance(M,Mh,ctx['aug']['Xi'])
    c=ctx['c'];S=ctx['S'];Sigma=ctx['Sigma'];ch=c+ell
    D0=scalar(S*c@Sigma@c.T);Dh=scalar(S*ch@Sh@ch.T)
    nominal_learned=scalar(S*c@C01@ch.T)
    energy=Dh+D0-2*nominal_learned
    linear=scalar(2*ctx['w']@Sigma@ell.T)
    changed_cross=scalar(2*ctx['w']@(C01-Sigma)@ell.T)
    actual=Dh-D0-linear
    diff_cov=Sh+Sigma-C01-C01.T
    diff_action_cross=(Sh-C01)@ell.T
    dvar=scalar(ell@Sh@ell.T)
    storage_energy=scalar(2*ctx['w']@diff_action_cross)+ctx['r']*dvar
    out.update(D0=D0,D=Dh,linear=linear,actual_remainder=actual,
               changed_cross=changed_cross,increment_energy=energy,
               paired_remainder_identity_error=abs(actual-changed_cross-energy),
               storage_energy_identity_error=abs(storage_energy-energy),
               cross_sylvester_residual=crossres,
               actual_absolute_remainder=abs(actual),
               remainder_slack=bound-abs(actual) if bound is not None else None,
               cross_slack=bound_cross-abs(changed_cross) if bound is not None else None,
               energy_slack=bound_energy-energy if bound is not None else None)
    return out

def main():
    source=old.source_records();pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={p['name']:p for p in old.core.plants()}
    ctx={(n,p):old.context(configs[n],p,pops[f'{n}_p{p}']) for n,p in {(r['plant'],r['p']) for r in source}}
    pri=np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz')['G_repair']
    sup=np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz')['G5']
    keys=set()
    for name,p in ctx:
      for N in [64,256,1024,8192]:
        rows=[r for r in source if (r['plant'],r['p'],r['N'])==(name,p,N)]
        stable=[r for r in rows if r['actual']['stable']]
        for r in rows:
            if r['rep'] in [0,1,2,3,17,63,127,199] or not r['actual']['stable']:keys.add(old.key(r))
        for r in [min(stable,key=lambda x:x['actual']['D']),max(stable,key=lambda x:x['actual']['D']),
                  min(stable,key=lambda x:abs(x['actual']['D']-pops[f'{name}_p{p}']['B2']))]:keys.add(old.key(r))
    rows=[];fail=[]
    def inspect(z,label):
        if z['loop']<1 and not z['stable']:fail.append(dict(label=label,kind='small_gain_stability'))
        if z['stable']:
            for name in ['paired_remainder_identity_error','storage_energy_identity_error']:
                if z[name]>1e-8*max(1,abs(z['D'])):fail.append(dict(label=label,kind=name,value=z[name]))
            for name in ['remainder_slack','cross_slack','energy_slack']:
                if z[name] is not None and z[name]<-1e-8*max(1,abs(z['D'])):fail.append(dict(label=label,kind=name,value=z[name]))
    for r in source:
        if old.key(r) not in keys:continue
        G=pri[r['source_index']] if r['scope']=='primary_saved_p4' else sup[r['source_index']]
        z=evaluate(G,ctx[r['plant'],r['p']]);inspect(z,old.key(r))
        z.update({k:r[k] for k in ['plant','p','N','rep','scope','source_index','n_windows']});z['original_actual']=r['actual']
        if z['stable']!=r['actual']['stable']:fail.append(dict(label=old.key(r),kind='saved_stability'))
        if z['stable'] and abs(z['D']-r['actual']['D'])>1e-8:fail.append(dict(label=old.key(r),kind='saved_cost'))
        rows.append(z)
    pert=[];rng=np.random.default_rng(2026102831)
    for (name,p),c in ctx.items():
        model=st.build(configs[name],p);G0=model['G']
        # Full coefficient bases at a finite scale, plus fixed random directions.
        directions=[]
        for j in range(G0.size):
            E=np.zeros_like(G0);E.flat[j]=.03;directions.append(('basis',j,.03,E))
        for rad in [1e-5,.001,.01,.05,.2,.5,1.]:
          for j in range(6):
            E=rng.normal(size=G0.shape);E*=rad/np.linalg.norm(E);directions.append(('random',j,rad,E))
        for kind,j,rad,E in directions:
            G=G0+model['Rh']@E@model['Si'];z=evaluate(G,c);inspect(z,(name,kind,j,rad))
            z.update(plant=name,p=p,kind=kind,index=j,normalized_radius=rad);pert.append(z)
    allrows=rows+pert;stable=[r for r in allrows if r['stable']]
    result=dict(source_records=len(source),source_unstable=sum(not r['actual']['stable'] for r in source),
        saved_fits_recomputed=len(rows),saved_unstable_recomputed=sum(not r['stable'] for r in rows),
        controlled_full_predictor_perturbations=len(pert),controlled_unstable=sum(not r['stable'] for r in pert),
        bound_valid_count=sum(r['bound'] is not None for r in allrows),
        maximum_paired_remainder_identity_error=max(r['paired_remainder_identity_error'] for r in stable),
        maximum_storage_energy_identity_error=max(r['storage_energy_identity_error'] for r in stable),
        minimum_remainder_slack=min(r['remainder_slack'] for r in stable if r['remainder_slack'] is not None),
        minimum_cross_slack=min(r['cross_slack'] for r in stable if r['cross_slack'] is not None),
        minimum_energy_slack=min(r['energy_slack'] for r in stable if r['energy_slack'] is not None),
        failures=fail)
    (HERE/'cost_remainder_rows.json').write_text(json.dumps(rows,indent=2))
    (HERE/'cost_perturbation_rows.json').write_text(json.dumps(pert,indent=2))
    (HERE/'cost_remainder_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
