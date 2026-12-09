"""Independent exact-row identity and projected bound audit, unchanged fits."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'): os.environ[key]='1'
import importlib.util, json, hashlib
import numpy as np

HERE=Path(__file__).resolve().parent; ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12b').exists(): BASE=ROOT.parent
def mod(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
sg=mod('audit_old_statistics',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
pb=mod('audit_old_planner',BASE/'mpc_step12b/planner/planner_bounds.py')
rg=mod('audit_new_geometry',ROOT/'planner/row_geometry.py')

def plan(G,q):
    Z,U=G[:,:q],G[:,q:];h=U.shape[1]
    return np.linalg.lstsq(np.vstack((U,np.eye(h))),np.vstack((-Z,np.zeros((h,q)))),rcond=None)[0]

def independent(G0,Gh,L):
    q=len(L);Z,U=G0[:,:q],G0[:,q:];Z1,U1=Gh[:,:q],Gh[:,q:]
    H=U.shape[1];F=plan(G0,q);F1=plan(Gh,q)
    A=np.eye(H)+U.T@U;av,ae=np.linalg.eigh(A);C=(ae/np.sqrt(av))@ae.T
    v=C[:,0];Ub=U@C;R=(Z+U@F)@L;Fb=F@L
    Eu=U1-U;Ez=(Z1-Z)@L
    Dt=Eu@C;Q=Ez+Eu@Fb;X=C@(Eu.T@R+U.T@Q)
    Slin=Ub.T@Dt+Dt.T@Ub;S=Slin+Dt.T@Dt
    exact=(F1[0]-F[0])@L;linear=-v@X
    identity=-v@Dt.T@Q+v@S@np.linalg.solve(np.eye(H)+S,X+Dt.T@Q)
    norms={k:float(np.linalg.norm(M,'fro') if M.ndim==2 else np.linalg.norm(M)) for k,M in
           dict(b=Dt,q=Q,x=X,s=Slin,l=Slin@v,a=Dt@v,linear=linear).items()}
    b,s=norms['b'],norms['s'];mu_options=[float(max(av))]
    if s<1:mu_options.append(1/(1-s))
    if b<1:mu_options.append(1/(1-b)**2)
    mu=min(mu_options)
    remainder=norms['a']*norms['q']+(norms['l']+norms['b']*norms['a'])*mu*(norms['x']+norms['b']*norms['q'])
    inv_actual=np.linalg.norm(np.linalg.inv(np.eye(H)+S),2)
    return dict(error=exact,linear=linear,remainder=exact-linear,identity=identity,norms=norms,
                bound=np.linalg.norm(linear)+remainder,remainder_bound=remainder,mu=mu,inverse_actual=inv_actual)

def main():
    rng=np.random.default_rng(2026102812)
    rows=[json.loads(x) for x in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
    pfit=np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz')
    sfit=np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz')
    gp=pfit['G_repair'];gs={4:sfit['G4'],5:sfit['G5']}
    configs={x['name']:x for x in sg.core.plants()}
    keys=sorted({(r['plant'],r['p']) for r in rows}); models={};cache={}
    for name,p in keys:
        m=sg.build(configs[name],p);models[(name,p)]=m
        q=m['q'];L=m['Sh'][:q,:q];c=pb.constants(m['G'],q,m['Sigma'][:q,:q],history_factor=L)
        cache[(name,p)]=(c,rg.row_geometry(c,m['Rh']))
    fail=[];out=[];maxidentity=maxmap=maxbound=maxdirect=maxinv=maxlinear=0.;minslack=1e100;minremslack=1e100
    def check(Gh,m,c,geo,label):
        nonlocal maxidentity,maxmap,maxbound,maxdirect,maxinv,maxlinear,minslack,minremslack
        G=m['G'];q=m['q'];L=m['Sh'][:q,:q]
        z=independent(G,Gh,L)
        T=m['Ri']@(Gh-G)@m['Sh'];v=T.ravel()
        new=rg.realized(T,c,m['Rh'],matrix_norm='fro')
        nmap={k:float(np.linalg.norm(J@v)) for k,J in geo['maps'].items()}
        maxmap=max(maxmap,max(abs(nmap[k]-z['norms'][k]) for k in nmap))
        maxidentity=max(maxidentity,float(np.max(abs(z['identity']-z['remainder']))))
        maxdirect=max(maxdirect,abs(np.linalg.norm(z['error'])-new['exact_error']))
        maxbound=max(maxbound,abs(z['bound']-new['bound'])/max(1,abs(z['bound'])))
        maxinv=max(maxinv,max(0,z['inverse_actual']-z['mu']))
        slack=z['bound']-np.linalg.norm(z['error']);rslack=z['remainder_bound']-np.linalg.norm(z['remainder'])
        minslack=min(minslack,float(slack));minremslack=min(minremslack,float(rslack))
        if slack < -1e-9 or rslack < -1e-9 or z['inverse_actual']>z['mu']+1e-9:fail.append(dict(label=label,slack=float(slack),remainder_slack=float(rslack)))
        return dict(label=label,exact_gain=float(np.linalg.norm(z['error'])),gain_bound=float(z['bound']),exact_remainder=float(np.linalg.norm(z['remainder'])),remainder_bound=float(z['remainder_bound']),inverse_bound=float(z['mu']),inverse_actual=float(z['inverse_actual']))
    for i,r in enumerate(rows):
        Gh=gp[r['source_index']] if r['scope']=='primary_saved_p4' else gs[r['p']][r['source_index']]
        m=models[(r['plant'],r['p'])];c,geo=cache[(r['plant'],r['p'])]
        z=check(Gh,m,c,geo,'fit_'+str(i));z.update(plant=r['plant'],p=r['p'],N=r['N'],rep=r['rep'],stable=r['actual']['stable'])
        out.append(z)
        if (i+1)%2000==0:print('Saved fits audited',i+1,flush=True)
    perts=[]
    for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
        m=models[(name,p)];c,geo=cache[(name,p)];G=m['G'];q=m['q']
        for rad in [.01,.2]:
            for k in range(G.size):
                T=np.zeros_like(G);T.flat[k]=rad
                z=check(G+m['Rh']@T@m['Si'],m,c,geo,f'basis_{name}_{rad}_{k}');perts.append(z)
        for rad in [1e-6,.001,.01,.05,.2,.5,1.]:
            for k in range(16):
                T=rng.normal(size=G.shape);T*=rad/np.linalg.norm(T,'fro')
                dG=m['Rh']@T@m['Si'];Gh=G+dG
                z=check(Gh,m,c,geo,f'random_{name}_{rad}_{k}');perts.append(z)
                h=1e-24;zz=G+1j*h*dG;U=zz[:,q:];Z=zz[:,:q]
                cs=(-np.linalg.solve(np.eye(len(U))+U.T@U,U.T@Z))[0].imag/h@m['Sh'][:q,:q]
                derivative=geo['maps']['linear']@T.ravel()
                maxlinear=max(maxlinear,float(np.max(abs(cs-derivative))))
    result=dict(saved_fits=len(out),saved_stable=sum(r['stable'] for r in out),saved_unstable=sum(not r['stable'] for r in out),controlled_perturbations=len(perts),failures=fail,
       max_exact_remainder_identity_error=maxidentity,max_projection_map_norm_error=maxmap,max_relative_bound_implementation_error=maxbound,max_direct_planner_error=maxdirect,max_inverse_bound_violation=maxinv,
       max_complex_step_derivative_error=maxlinear,minimum_bound_slack=minslack,minimum_remainder_slack=minremslack)
    (HERE/'planner_checks.json').write_text(json.dumps(result,indent=2))
    (HERE/'learned_projection_checks.json').write_text(json.dumps(out,separators=(',',':')))
    (HERE/'perturbation_checks.json').write_text(json.dumps(perts,separators=(',',':')))
    print(json.dumps(result,indent=2))
if __name__=='__main__':main()
