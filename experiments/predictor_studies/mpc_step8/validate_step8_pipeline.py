"""Independent validation of mappings, dependence constants, and Step 7 reconstruction."""
from pathlib import Path
import sys,json
import numpy as np
from scipy.linalg import toeplitz
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))  # Flat prior archive plus sibling new-step folders.
for p in ['mpc_step4a','mpc_step4b','mpc_step7','mpc_step8']:sys.path.insert(0,str(HERE.parent/p))
from history_cost import augment,lift,stationary_cost
from population_history import population_predictor
from step8_certificate import metric,n2,nf,error_bound,training,radius,eps_iid,eps_trajectory,CASES

rng=np.random.default_rng(20261022)
A=np.array([[.5,1.],[0,.75]]);B=np.array([[.25],[1.]]);C=np.array([[1.,0.]]);W=np.eye(2);V=np.ones((1,1))

def getblocks(model,F,h):
    lifted=lift(model,W,V,F,h)
    D=np.vstack([D for M,Om,K in lifted['phases'] for D in [model['O']@M,K]])/np.sqrt(h)
    k=sum(np.trace(model['O']@Om@model['O'].T) for M,Om,K in lifted['phases'])/h
    return lifted['M'],lifted['Omega'],D.T@D,k,D

max_cost=0.;max_bound_ratio=0.;mappings=0;planners=0
for p in [1,2,4]:
    H=5;pop=population_predictor(A,B,C,np.eye(1),W,V,p,H);F=pop['F'];model=augment(A,B,C,p)
    for rep in range(20):
        eps=10**rng.uniform(-7,-3)
        dU=rng.normal(size=pop['Gu'].shape);dU*=eps/n2(dU)
        dZ=rng.normal(size=pop['Gz'].shape);dZ*=eps/n2(dZ)
        U=pop['Gu']+dU;Z=pop['Gz']+dZ
        Fh=-np.linalg.solve(np.eye(H)+U.T@U,U.T@Z)
        u,z,f=n2(pop['Gu']),n2(pop['Gz']),n2(F)
        eta=np.sqrt(min(F.shape))*((u+z+2*u*f)*eps+(1+f)*eps*eps)
        assert nf(Fh-F)<=eta+1e-12;planners+=1
        for h in [1,2,4]:
            M,N,Q,k,D=getblocks(model,F,h)
            if max(abs(np.linalg.eigvals(M)))>=1:continue
            m=metric(M,N,Q,k);Mh,Nh,Qh,kh,Dh=getblocks(model,Fh,h)
            lm2=ld2=0.
            # M and D are affine in F. Unit-basis differences determine the linear maps.
            for ix in np.ndindex(F.shape):
                E=np.zeros_like(F);E[ix]=1
                Me,Ne,Qe,ke,De=getblocks(model,F+E,h)
                lm2+=nf(m['T']@(Me-M)@m['Ti'])**2
                ld2+=nf((De-D)@m['Ti'])**2
            eM=np.sqrt(lm2)*eta;eQ=2*n2(D@m['Ti'])*np.sqrt(ld2)*eta+ld2*eta*eta
            assert np.allclose(Nh,N) and kh==k
            assert n2(m['T']@(Mh-M)@m['Ti'])<=eM+1e-12
            assert nf(m['Ti'].T@(Qh-Q)@m['Ti'])<=eQ+1e-12
            bh=error_bound(m,eM,0,eQ)
            true=stationary_cost(model,W,V,Fh,h)
            if np.isfinite(bh):
                assert true['stable'];err=abs(true['J']-m['J']);assert err<=bh+1e-9
                max_bound_ratio=max(max_bound_ratio,err/bh)
            nominal=stationary_cost(model,W,V,F,h);max_cost=max(max_cost,abs(nominal['J']-m['J']))
            mappings+=1

# Direct finite Toeplitz covariance calculation checks the trajectory cross-lag formula.
max_cov=0.;k_ratios=[]
for name,a,s in CASES:
    tr=training(a,s);P=tr['P'];b=tr['b'];vz=tr['V'];ve=tr['R'];N=80
    gamma=np.array([vz]+[P*a**k for k in range(1,N+1)]);Kz=toeplitz(gamma)
    S=np.zeros((2*N,N+1));S[:N,:N]=np.eye(N)/np.sqrt(vz)
    S[N:,:N]-=b*np.eye(N)/np.sqrt(ve);S[N:,1:]+=np.eye(N)/np.sqrt(ve)
    KN=S@Kz@S.T
    for k in [0,1,2,5,20]:
        g=lambda i:vz if i==0 else P*a**abs(i)
        analytic=np.array([[g(k)/vz,(g(k+1)-b*g(k))/np.sqrt(vz*ve)],[(g(k-1)-b*g(k))/np.sqrt(vz*ve),((1+b*b)*g(k)-b*(g(k+1)+g(k-1)))/ve]])
        direct=KN[np.ix_([0,N],[k,N+k])];max_cov=max(max_cov,nf(analytic-direct));assert np.allclose(analytic,direct)
    kval=float(np.linalg.eigvalsh(KN)[-1]);assert kval<=tr['kappa']+1e-10;k_ratios.append(kval/tr['kappa'])

raw=json.loads((HERE.parent/'mpc_step7/step7_controlled_rerun.json').read_text());coverage=[]
for name,a,s in CASES:
    tr=training(a,s);safe=radius(a,s)['epsilon_safe']
    for mode,fun in [('trajectory',eps_trajectory),('independent',eps_iid)]:
        for N in [32,128,512,2048,8192]:
            rr=[r for r in raw if r['case']==name and r['mode']==mode and r['N']==N and r['method']=='observation_only']
            err=np.array([abs(r['b']-tr['b']) for r in rr]);e=fun(N,a,s)
            cert=[r for r,x in zip(rr,err) if x<=safe]
            gap=radius(a,s)['population_delta']
            bad=sum(not(r['h1']['stable'] and r['h2']['stable']) or np.sign(r['h2']['J']-r['h1']['J'])!=np.sign(gap) for r in cert)
            assert bad==0
            coverage.append(dict(case=name,mode=mode,N=N,total=len(rr),finite_confidence_radius=bool(np.isfinite(e)),confidence_radius=e if np.isfinite(e) else None,errors_outside_radius=int(np.sum(err>e)),empirical_95pct_error=float(np.quantile(err,.95)),within_deterministic_radius=len(cert),certified_wrong=int(bad)))
sm=json.loads((HERE.parent/'mpc_step7/step7_rerun_summary.json').read_text())
expected={'beneficial':(-.8283942795058482,200),'harmful':(.11735271259085436,0),'near_tie':(.005415676587309437,85),'original':(-1.45935331590228,200)}
for row in sm['full']:
    if row['initialization']=='zero' and row['N']==8192 and row['method']=='observation_only':
        val,wins=expected[row['case']];assert abs(row['mean_delta']-val)<1e-12 and row['h2_wins']==wins
result=dict(planner_perturbations=planners,full_history_mapping_checks=mappings,max_cost_disagreement=max_cost,max_cost_error_to_bound_ratio=max_bound_ratio,max_lag_covariance_error=max_cov,finite_covariance_norm_to_uniform_bound=k_ratios,step7_record_reproduction='All four primary N=8192 mean gaps match to <1e-12 and all win counts match.',coverage=coverage)
(HERE/'step8_pipeline_validation.json').write_text(json.dumps(result,indent=2));print(json.dumps({k:v for k,v in result.items() if k!='coverage'},indent=2))
