"""Step12B fixed-data fitting-error diagnostics, with separately constructed bounds.

Known plant/population quantities are auditor-only. No actual learned-controller
covariance or cost enters a certificate. The primary saved Step11 fits are not
changed. Supplemental p4/p5 fits share the original raw trajectory budget.
"""
from pathlib import Path
import os
for var in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var]='1'
import sys, json, hashlib, importlib.util
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import beta

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=next(p for p in [ROOT.parent/'research_step12a/baseline/mpc_step11',ROOT.parent/'mpc_step11'] if p.exists())
A12=next(p for p in [ROOT.parent/'research_step12a',ROOT.parent/'mpc_step12a'] if p.exists())
sys.path.insert(0,str(BASE/'experiment'))
import step11_core as core
sys.path.insert(0,str(ROOT/'planner'))
import planner_bounds as pb

def sym(x):return (x+x.T)/2
def scalar(x):return float(np.asarray(x).item())
def serialize(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)):return x.item()
    if isinstance(x,dict):return {k:serialize(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [serialize(v) for v in x]
    return x
def inflate(x):return float(np.nextafter(x*(1+1e-12)+1e-14,np.inf))
def op(x):return float(np.linalg.norm(x,2))

def constants(config,p,U,B2):
    """Population constants; this never examines a fitted predictor."""
    pop=core.population(config,p,H=10); f=pop['F'][:1]
    o=core.oracle(config); a=core.augmented(config,p,include_oracle=True,o=o)
    Z,b=a['Z'],a['B']; M=a['A']+b@f@Z
    Sigma=sym(solve_discrete_lyapunov(M,a['Xi']))
    Sigma_z=sym(Z@Sigma@Z.T)
    # The exploration input is fresh independent unit-variance at each step.
    physical=core.augmented(config,p,include_oracle=False)
    Sigma_tr=sym(solve_discrete_lyapunov(physical['A'],physical['Xi']+physical['B']@physical['B'].T))
    Gamma=sym(physical['Z']@Sigma_tr@physical['Z'].T)
    L=np.linalg.cholesky(Gamma); Cw=np.linalg.solve(L,Z)
    covw=sym(np.linalg.solve(L,np.linalg.solve(L,Sigma_z).T).T)
    nu=float(np.sqrt(np.linalg.eigvalsh(covw)[-1]))
    c=f@Z-o['K']@a['mean']; s=float(o['S'].item())
    P=sym(solve_discrete_lyapunov(M.T,np.eye(len(M))))
    eig,v=np.linalg.eigh(P); Pi2=(v/np.sqrt(eig))@v.T
    contraction=float(np.sqrt(max(0.,1-1/eig[-1])))
    Bmetric=float(np.sqrt(scalar(b.T@P@b)))
    term=M*0+np.eye(len(M)); zimp=[]; eimp=[]; beta_partial=0.; kappa_partial=0.
    target=64
    while True:
        while len(zimp)<target:
            vj=term@b
            zi=Z@vj
            zimp.append(zi.ravel()); eimp.append(scalar(c@vj))
            beta_partial+=float(np.linalg.norm(np.linalg.solve(L,zi)))
            kappa_partial+=abs(eimp[-1]); term=term@M
        beta_tail=op(Cw@term@Pi2)*Bmetric/(1-contraction)
        kappa_tail=op(c@term@Pi2)*Bmetric/(1-contraction)
        if max(beta_tail,kappa_tail)<1e-10:break
        target*=2
        if target>16384:raise RuntimeError('Tail unresolved at documented effort cap.')
    beta_upper=inflate(beta_partial+beta_tail)
    kappa=inflate(np.sqrt(s)*(1+kappa_partial+kappa_tail))
    gap=float(np.sqrt(B2)-np.sqrt(U)) if U is not None else None
    radius=gap/(kappa*nu+beta_upper*gap) if gap is not None and gap>0 else None
    pc=pb.constants(pop['G'],2*p-1,Gamma)
    pred_radius=None
    if radius:
        low,high=0.,radius/max(1e-30,pc['global_constant'])
        while pb.uniform_bound(high,pc)['bound']<radius:high*=2
        for _ in range(80):
            mid=(low+high)/2
            if pb.uniform_bound(mid,pc)['bound']<radius:low=mid
            else:high=mid
        pred_radius=low
    return dict(plant=config['name'],p=p,U=U,B2=B2,population=pop,
        M=M,b=b,Z=Z,mean=a['mean'],c=c,S=s,Gamma=Gamma,L=L,Sigma=Sigma,Sigma_z=Sigma_z,
        whitening_covariance=covw,nu=nu,beta=beta_upper,kappa=kappa,
        gap_sqrt=gap,gain_radius=radius,predictor_fro_radius=pred_radius,
        impulse_z=np.array(zimp),impulse_e=np.array(eimp),
        tail=dict(terms=len(zimp),metric=P,contraction=contraction,
                  beta_partial=beta_partial,beta_tail=beta_tail,
                  kappa_partial=kappa_partial,kappa_tail=kappa_tail,
                  metric_residual=float(np.linalg.norm(P-M.T@P@M-np.eye(len(M))))),
        planner_constants=pc,reference_rho=float(max(abs(np.linalg.eigvals(M)))))

def evaluate_fit(G,F,c):
    """Learned coefficient diagnostic. No deployed learned cost is called."""
    dF=F[:1]-c['population']['F'][:1]
    delta=float(np.linalg.norm(dF@c['L']))
    alpha=float(np.sqrt(max(0.,scalar(dF@c['Sigma_z']@dF.T))))
    eta=inflate(float(np.sum(np.abs(c['impulse_z']@dF.ravel())))+delta*c['tail']['beta_tail'])
    uniform_eta=delta*c['beta']
    U=c['U'];B2=c['B2']
    def value(a,e):
        return float((np.sqrt(U)+c['kappa']*a/(1-e))**2) if U is not None and e<1 else None
    direct=value(alpha,eta)
    uniform=value(c['nu']*delta,uniform_eta)
    planner=pb.realized_bounds(G,c['population']['G'],2*c['p']-1,c['Gamma'],c['planner_constants'])
    planner_delta=min(planner['uniform_fro']['bound'],planner['global_spectral_bound'])
    full=value(c['nu']*planner_delta,c['beta']*planner_delta)
    return dict(delta_gain=delta,forcing_rms=alpha,loop_l1_bound=eta,
        uniform_loop_bound=uniform_eta,directional_stability=eta<1,
        uniform_stability=uniform_eta<1,full_predictor_stability=c['beta']*planner_delta<1,
        population_margin_positive=c['gain_radius'] is not None,
        directional_cost_bound=direct,uniform_gain_cost_bound=uniform,full_predictor_cost_bound=full,
        directional_certificate=direct is not None and direct<B2,
        uniform_gain_certificate=uniform is not None and uniform<B2,
        full_predictor_certificate=full is not None and full<B2,
        predictor_fro_certificate=c['predictor_fro_radius'] is not None and planner['predictor_fro']<c['predictor_fro_radius'],
        planner=planner)

def supplemental(config,index):
    """No additional raw samples: drop t=3, fit both p4 and p5 at t>=4."""
    out=[]; gs4=[];gs5=[];fs4=[];fs5=[];sc=[]
    for rep in range(core.REPS):
        y,u=core.trajectory(config,index,rep)
        for N in core.NS:
            t=np.arange(4,N+3)
            hist=np.column_stack([y[t+j] for j in range(-4,1)]+[u[t+j] for j in range(-4,0)])
            future=np.column_stack([u[t+j] for j in range(10)])
            target=np.column_stack([y[t+j] for j in range(1,11)])
            full=np.hstack((hist,future,target));scatter=full.T@full
            fits={}
            for p in (4,5):
                hi=[1,2,3,4,6,7,8] if p==4 else list(range(9))
                ii=hi+list(range(9,19)); jj=list(range(19,29))
                G=np.linalg.solve(scatter[np.ix_(ii,ii)],scatter[np.ix_(ii,jj)]).T
                F=core.planner(G,2*p-1)
                fits[p]=(G,F)
            out.append(dict(plant=config['name'],rep=rep,N_raw_budget=N,n_windows=N-1))
            gs4.append(fits[4][0]);fs4.append(fits[4][1]);gs5.append(fits[5][0]);fs5.append(fits[5][1]);sc.append(scatter)
    np.savez_compressed(HERE/'supplemental_fits.npz',G4=gs4,F4=fs4,G5=gs5,F5=fs5,scatter=sc,
                        rep=np.array([r['rep'] for r in out]),N=np.array([r['N_raw_budget'] for r in out]))
    return out,gs4,fs4,gs5,fs5

def add_audit(r,actual,c):
    r['actual']=actual
    r['actual_repair_below_floor']=bool(actual['stable'] and actual['D']<c['B2'])
    r['certificate_contradiction']=bool(any(r[k] for k in ['directional_certificate','uniform_gain_certificate','full_predictor_certificate']) and not r['actual_repair_below_floor'])
    for label,field,stable in [('directional','directional_cost_bound','directional_stability'),('uniform_gain','uniform_gain_cost_bound','uniform_stability'),('full_predictor','full_predictor_cost_bound','full_predictor_stability')]:
        r[label+'_stability_contradiction']=bool(r[stable] and not actual['stable'])
        bound=r[field]
        r[label+'_cost_bound_slack']=None if bound is None or not actual['stable'] else bound-actual['D']
    return r

def summarize(rows):
    groups=[]
    for scope in sorted(set(r['scope'] for r in rows)):
        rr0=[r for r in rows if r['scope']==scope]
        for plant in dict.fromkeys(r['plant'] for r in rr0):
            for N in core.NS:
                rr=[r for r in rr0 if r['plant']==plant and r['N']==N]
                if not rr:continue
                keys=['directional_certificate','uniform_gain_certificate','full_predictor_certificate','predictor_fro_certificate','actual_repair_below_floor','directional_stability','uniform_stability']
                g=dict(scope=scope,plant=plant,N=N,total=len(rr),actual_stable=sum(r['actual']['stable'] for r in rr))
                for k in keys:g[k]=sum(r[k] for r in rr)
                g['delta_gain_median']=float(np.median([r['delta_gain'] for r in rr]))
                g['predictor_fro_median']=float(np.median([r['planner']['predictor_fro'] for r in rr]))
                g['predictor_spectral_median']=float(np.median([r['planner']['predictor_spectral'] for r in rr]))
                g['pointwise_exact_95CI_directional_frequency']=[float(beta.ppf(.025,g['directional_certificate'],len(rr)-g['directional_certificate']+1)) if g['directional_certificate'] else 0.,float(beta.ppf(.975,g['directional_certificate']+1,len(rr)-g['directional_certificate'])) if g['directional_certificate']<len(rr) else 1.]
                groups.append(g)
    return dict(total_rows=len(rows),certificate_contradictions=sum(r['certificate_contradiction'] for r in rows),
        directional_stability_contradictions=sum(r['directional_stability_contradiction'] for r in rows),
        uniform_stability_contradictions=sum(r['uniform_gain_stability_contradiction'] for r in rows),
        full_predictor_stability_contradictions=sum(r['full_predictor_stability_contradiction'] for r in rows),
        minimum_directional_cost_bound_slack=min(r['directional_cost_bound_slack'] for r in rows if r['directional_cost_bound_slack'] is not None),
        maximum_planner_identity_residual=max(r['planner']['normal_identity_residual'] for r in rows),groups=groups)

def run():
    certs=json.loads((A12/'experiment/population_results.json').read_text())
    a12={(r['plant'],r['p']):r for r in certs if r['mode']=='standard_H10_primary'}
    configs=core.plants();cmap={}
    for cfg in configs:
        row=a12[cfg['name'],4]
        cmap[cfg['name'],4]=constants(cfg,4,row['U'],row['B2'])
    ci=next(i for i,c in enumerate(configs) if c['name']=='coupled_a0.85_v10')
    cfg=configs[ci];row=a12[cfg['name'],5]
    cmap[cfg['name'],5]=constants(cfg,5,row['U'],row['B2'])
    (HERE/'population_constants.json').write_text(json.dumps(serialize({f'{k[0]}_p{k[1]}':v for k,v in cmap.items()}),indent=2))
    raw=[json.loads(line) for line in (BASE/'experiment/step11_raw.jsonl').open()]
    z=np.load(BASE/'experiment/step11_fits_statistics.npz'); G=z['G_repair'];F=z['F_repair']
    rows=[]
    for i,old in enumerate(raw):
        c=cmap[old['case'],4]
        r=dict(scope='primary_saved_p4',plant=old['case'],p=4,N=old['N'],rep=old['rep'],source_index=i,n_windows=old['N'])
        r.update(evaluate_fit(G[i],F[i],c));add_audit(r,old['controllers']['repair']['h1'],c);rows.append(r)
    sup,gs4,fs4,gs5,fs5=supplemental(cfg,ci)
    for i,base in enumerate(sup):
        pair={}
        for p,gs,fs in [(4,gs4,fs4),(5,gs5,fs5)]:
            c=cmap[cfg['name'],p]
            r=dict(scope=f'supplement_matched_p{p}',plant=cfg['name'],p=p,N=base['N_raw_budget'],rep=base['rep'],source_index=i,n_windows=base['n_windows'])
            r.update(evaluate_fit(gs[i],fs[i],c))
            actual=core.stationary(cfg,fs[i],p,1)
            add_audit(r,actual,c);rows.append(r);pair[p]=actual
        sup[i]['actual_p4']=pair[4];sup[i]['actual_p5']=pair[5]
        sup[i]['J5_minus_J4']=pair[5]['J']-pair[4]['J'] if pair[4]['stable'] and pair[5]['stable'] else None
    with (HERE/'fitting_diagnostics.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(serialize(r),separators=(',',':'))+'\n')
    (HERE/'supplemental_pairs.json').write_text(json.dumps(serialize(sup),indent=2))
    summary=summarize(rows);(HERE/'summary.json').write_text(json.dumps(summary,indent=2))
    (HERE/'source_manifest.json').write_text(json.dumps({str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [HERE/'step12b_evaluate.py',HERE/'protocol.json',ROOT/'planner/planner_bounds.py']},indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2))
    for g in summary['groups']:
        if g['plant'] in ['coupled_a0.85_v1','coupled_a0.85_v10']:print(g)

if __name__=='__main__':run()
