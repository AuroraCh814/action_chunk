"""Independent Step 12E common-noise covariance and cost audit.

Uses separate nominal/learned covariance equations and a cross Sylvester
equation, rather than the production [nominal; difference] state lift.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'
import importlib.util
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists(): BASE=ROOT.parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

core=load('step12e_audit_core',BASE/'mpc_step11/experiment/step11_core.py')

def key(row):
    return row['scope'],row['plant'],row['p'],row['N'],row['rep'],row['source_index']

def plan(G,q):
    U=G[:,q:];Z=G[:,:q]
    return np.linalg.lstsq(np.vstack((U,np.eye(U.shape[1]))),
                           np.vstack((-Z,np.zeros((U.shape[1],q)))),rcond=None)[0]

def cross_covariance(M,N,Xi):
    # Column-major vec(M C N')=(N kron M)vec(C).
    q=len(M)
    C=np.linalg.solve(np.eye(q*q)-np.kron(N,M),Xi.reshape(-1,order='F')).reshape((q,q),order='F')
    return C,float(np.linalg.norm(C-M@C@N.T-Xi))

def context(config,p,pop):
    o=core.oracle(config);aug=core.augmented(config,p,True,o)
    G=core.population(config,p)['G'];f0=plan(G,2*p-1)[0]
    M=aug['A']+aug['B']@f0[None,:]@aug['Z']
    c=f0[None,:]@aug['Z']-o['K']@aug['mean'];S=float(o['S'].item())
    Sigma=solve_discrete_lyapunov(M,aug['Xi'],method='direct')
    P=solve_discrete_lyapunov(M.T,S*c.T@c,method='direct')
    w=S*c+aug['B'].T@P@M
    rr=float(S+(aug['B'].T@P@aug['B']).item())
    grad=(2*w@Sigma@aug['Z'].T).ravel()
    return dict(config=config,p=p,pop=pop,aug=aug,f0=f0,M=M,c=c,S=S,Sigma=Sigma,P=P,w=w,r=rr,gradient=grad)

def evaluate(G,c):
    f=plan(G,2*c['p']-1)[0]
    L=(f-c['f0'])[None,:]@c['aug']['Z']
    Mh=c['M']+c['aug']['B']@L
    rho=float(max(abs(np.linalg.eigvals(Mh))))
    out=dict(stable=rho<1,rho=rho)
    if rho>=1:return out
    Sh=solve_discrete_lyapunov(Mh,c['aug']['Xi'],method='direct')
    C01,res=cross_covariance(c['M'],Mh,c['aug']['Xi'])
    ch=c['c']+L;S=c['S'];Sig=c['Sigma']
    D0=float((S*c['c']@Sig@c['c'].T).item())
    Dh=float((S*ch@Sh@ch.T).item())
    paired=float((S*c['c']@C01@ch.T).item())
    cross=paired-D0
    energy=Dh+D0-2*paired
    dvar=float((L@Sh@L.T).item())
    advantage=float((2*c['w']@Sh@L.T+c['r']*L@Sh@L.T).item())
    linear=float(c['gradient']@(f-c['f0']))
    force=float(np.sqrt(((f-c['f0'])[None,:]@np.asarray(c['pop']['Sigma_z'])@(f-c['f0'])[:,None]).item()))
    tol=1e-10*max(1.,Dh,D0)
    assert energy>=-tol
    triangle=(np.sqrt(D0)+np.sqrt(max(0.,energy)))**2
    transfer=(np.sqrt(D0)+c['pop']['kappa']*np.sqrt(dvar))**2
    out.update(D0=D0,D=Dh,cross=cross,energy=energy,dvariance=dvar,
               paired_gap=Dh-D0,advantage_gap=advantage,gradient_term=linear,
               force=force,cross_covariance_residual=res,
               cost_identity_error=abs(Dh-D0-2*cross-energy),
               advantage_identity_error=abs(Dh-D0-advantage),
               response_cross_loss=triangle-Dh,response_transfer_loss=transfer-triangle)
    return out

def gradient_check(c):
    errors=[];q=len(c['f0']);eps=1e-5
    def cost(f):
        L=(f-c['f0'])[None,:]@c['aug']['Z']
        M=c['M']+c['aug']['B']@L;ch=c['c']+L
        cov=solve_discrete_lyapunov(M,c['aug']['Xi'],method='direct')
        return float((c['S']*ch@cov@ch.T).item())
    for i in range(q):
        direction=np.zeros(q);direction[i]=eps
        fd=(cost(c['f0']+direction)-cost(c['f0']-direction))/(2*eps)
        errors.append(abs(fd-c['gradient'][i]))
    return dict(maximum_gradient_finite_difference_error=max(errors),coordinate_errors=errors)

def source_records():
    rows=[json.loads(s) for s in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
    return [r for r in rows if (r['scope'],r['plant'],r['p']) in {
      ('primary_saved_p4','coupled_a0.85_v1',4),('supplement_matched_p5','coupled_a0.85_v10',5)}]

if __name__=='__main__':
    rows=source_records()
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    configs={c['name']:c for c in core.plants()}
    contexts={(name,p):context(configs[name],p,pops[f'{name}_p{p}']) for name,p in {(r['plant'],r['p']) for r in rows}}
    pri=np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz')['G_repair']
    sup=np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz')['G5']
    # Fixed replication subset plus every instability and the stable cost extrema.
    selected=set()
    for name,p in contexts:
      for N in [64,256,1024,8192]:
        group=[r for r in rows if (r['plant'],r['p'],r['N'])==(name,p,N)]
        stable=[r for r in group if r['actual']['stable']]
        for r in group:
            if r['rep'] in [0,1,2,3,17,63,127,199] or not r['actual']['stable']:selected.add(key(r))
        for r in [min(stable,key=lambda r:r['actual']['D']),max(stable,key=lambda r:r['actual']['D']),
                  min(stable,key=lambda r:abs(r['actual']['D']-pops[f'{name}_p{p}']['B2']))]:selected.add(key(r))
    audited=[];failures=[]
    for r in rows:
        if key(r) not in selected:continue
        G=pri[r['source_index']] if r['scope']=='primary_saved_p4' else sup[r['source_index']]
        value=evaluate(G,contexts[r['plant'],r['p']]);value.update({x:r[x] for x in ['scope','plant','p','N','rep','source_index','n_windows']})
        value['original_actual']=r['actual']
        if value['stable']!=r['actual']['stable']:failures.append(dict(key=key(r),kind='stability'))
        if value['stable']:
            discrepancy=abs(value['D']-r['actual']['D']);value['saved_cost_discrepancy']=discrepancy
            if discrepancy>1e-8*max(1.,value['D']):failures.append(dict(key=key(r),kind='cost'))
            if min(value['response_cross_loss'],value['response_transfer_loss'])< -1e-8:failures.append(dict(key=key(r),kind='nested_response'))
            if value['advantage_identity_error']>1e-8*max(1.,value['D']):failures.append(dict(key=key(r),kind='advantage'))
        audited.append(value)
    gradients={f'{name}_p{p}':gradient_check(c) for (name,p),c in contexts.items()}
    result=dict(original_selected_fit_count=len(rows),original_selected_unstable=sum(not r['actual']['stable'] for r in rows),
                independently_recomputed=len(audited),recomputed_unstable=sum(not r['stable'] for r in audited),
                gradient_checks=gradients,failures=failures,
                max_saved_cost_discrepancy=max(r.get('saved_cost_discrepancy',0.) for r in audited),
                max_cross_covariance_residual=max(r.get('cross_covariance_residual',0.) for r in audited),
                max_advantage_identity_error=max(r.get('advantage_identity_error',0.) for r in audited))
    (HERE/'independent_paired_rows.json').write_text(json.dumps(audited,indent=2))
    (HERE/'independent_paired_checks.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))
