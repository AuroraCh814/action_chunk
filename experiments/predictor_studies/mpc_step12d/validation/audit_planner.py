"""Independent projected first-action and response audit on preserved fits."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12b').exists():BASE=ROOT.parent
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
st=mod('audit_response_statistics_old',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
pb=mod('audit_response_planner_old',BASE/'mpc_step12b/planner/planner_bounds.py')
rg=mod('audit_response_geometry',ROOT/'planner/response_geometry.py')

def plan(G,q):
 Z,U=G[:,:q],G[:,q:];h=U.shape[1]
 return np.linalg.lstsq(np.vstack((U,np.eye(h))),np.vstack((-Z,np.zeros((h,q)))),rcond=None)[0]
def norm(V):return float(np.linalg.norm(V))
def positive_root(M):
 w,V=np.linalg.eigh((M+M.T)/2)
 if w[0]<=0:raise ValueError('Independent primary covariance factor requires positive eigenvalues; retain and inspect any failure.')
 return (V*np.sqrt(w))@V.T

def build(config,p,pop):
 m=st.build(config,p);G=m['G'];q=m['q'];L=m['Sh'][:q,:q]
 F=plan(G,q);U=G[:,q:];Z=G[:,:q];A=np.eye(len(U))+U.T@U;w,V=np.linalg.eigh(A);C=(V/np.sqrt(w))@V.T
 E=positive_root(np.array(pop['Sigma_z']));W=np.linalg.solve(L,E)
 M=np.array(pop['M']);b=np.array(pop['b']);Zh=np.array(pop['Z']);J=len(pop['impulse_z'])
 powers=[];z=b.copy()
 for j in range(J):powers.append((Zh@z).ravel());z=M@z
 impulses=np.array(powers);Ws=np.linalg.solve(L,impulses.T)
 c=pb.constants(G,q,m['Sigma'][:q,:q],history_factor=L);geo=rg.old.row_geometry(c,m['Rh'])
 pw=rg.response_weights(pop,L)
 # Reconstruct the analytic tail from a different eigensolver route.
 metric=np.array(pop['tail']['metric']);ev,evec=np.linalg.eigh(metric);invroot=(evec/np.sqrt(ev))@evec.T
 rho=np.sqrt(1-1/ev[-1]);zJ=np.linalg.matrix_power(M,J)
 tail=np.linalg.norm(np.linalg.solve(L,Zh)@zJ@invroot,2)*np.sqrt(float((b.T@metric@b).item()))/(1-rho)
 # A direct finite tail sum provides a numerical lower check of the analytic envelope.
 tail_partial=0.;z=np.linalg.matrix_power(M,J)@b
 for j in range(256):tail_partial+=norm(np.linalg.solve(L,Zh@z));z=M@z
 # Independent covariance expansion in positive noise energies.
 ao=st.core.augmented(config,p,include_oracle=True,o=st.core.oracle(config));Xi=ao['Xi'];cov=np.zeros_like(Xi);P=np.eye(len(M))
 for j in range(768):cov+=P@Xi@P.T;P=M@P
 covariance_error=float(np.max(abs(Zh@cov@Zh.T-np.array(pop['Sigma_z']))))
 audit=dict(plant=config['name'],p=p,minimum_forcing_covariance_eigenvalue=float(np.linalg.eigvalsh(pop['Sigma_z'])[0]),
   factor_residual=float(np.max(abs(E@E.T-np.array(pop['Sigma_z'])))),
   new_factor_error=float(np.max(abs(E-pw['forcing_factor']))),
   impulse_error=float(np.max(abs(impulses-np.array(pop['impulse_z'])))),
   impulse_normalization_error=float(np.max(abs(Ws-np.hstack(pw['impulses'])))),
   analytic_tail_reconstruction_error=abs(tail-pop['tail']['beta_tail']),
   direct_tail_partial=tail_partial,analytic_tail=tail,
   tail_metric_residual=float(np.linalg.norm(metric-M.T@metric@M-np.eye(len(M)))),
   covariance_energy_expansion_error=covariance_error,forcing_psd_diagonal_shift=pw['covariance_factor_audit']['diagonal_shift'])
 return dict(model=m,G=G,q=q,L=L,F=F,U=U,C=C,v=C[:,0],Fbar=F@L,Rbar=(Z+U@F)@L,A_norm=float(w[-1]),
             W=W,Ws=Ws,pop=pop,pw=pw,c=c,geo=geo,audit=audit)

def evaluate(Gh,c):
 q=c['q'];U=c['U'];F=c['F'];C=c['C'];v=c['v'];L=c['L']
 Eu=Gh[:,q:]-U;Ez=Gh[:,:q]-c['G'][:,:q];Fh=plan(Gh,q)
 D=Eu@C;Q=Ez@L+Eu@c['Fbar'];X=C@(Eu.T@c['Rbar']+U.T@Q)
 S1=(U@C).T@D+D.T@(U@C);S=S1+D.T@D;M=np.eye(len(U))+S
 error=(Fh[0]-F[0])@L;linear=-v@X
 common=dict(b=norm(D),s=norm(S1),l=norm(S1@v),a=norm(D@v))
 mu_candidates=[c['A_norm']]
 if common['s']<1:mu_candidates.append(1/(1-common['s']))
 if common['b']<1:mu_candidates.append(1/(1-common['b'])**2)
 mu=min(mu_candidates);coef=(common['l']+common['b']*common['a'])*mu
 def bound(W):
  QW=Q@W;XW=X@W;lin=linear@W;exact=error@W
  qq=norm(QW);xx=norm(XW);rem=common['a']*qq+coef*(xx+common['b']*qq)
  identity=v@S@np.linalg.solve(M,(X+D.T@Q)@W)-v@D.T@Q@W
  return dict(bound=norm(lin)+rem,remainder=rem,exact=norm(exact),exact_remainder=norm(exact-lin),
              identity_error=float(np.max(abs(identity-(exact-lin)))),projected=dict(q=qq,x=xx,linear=norm(lin)))
 full=bound(np.eye(q));forcing=bound(c['W'])
 QI=Q@c['Ws'];XI=X@c['Ws'];linI=linear@c['Ws'];exactI=error@c['Ws']
 qq=np.linalg.norm(QI,axis=0);xx=np.linalg.norm(XI,axis=0)
 remI=common['a']*qq+coef*(xx+common['b']*qq)
 impulse_bounds=np.abs(linI)+remI
 p=c['pop'];tail=p['tail']['beta_tail']
 direct_force=forcing['bound'];direct_loop=float(sum(impulse_bounds)+tail*full['bound'])
 force=min(direct_force,p['nu']*full['bound']);loop=min(direct_loop,p['beta']*full['bound'])
 exact_force=norm((Fh[0]-F[0])@positive_root(np.array(p['Sigma_z'])))
 exact_loop=float(sum(abs(exactI))+tail*norm(error))
 gamma=p['gap_sqrt'];valid=gamma is not None and gamma>0 and p['U']<p['B2']
 cert=valid and p['kappa']*force+gamma*loop<gamma
 cost=(np.sqrt(p['U'])+p['kappa']*force/(1-loop))**2 if valid and loop<1 else None
 T=c['model']['Ri']@(Gh-c['G'])@c['model']['Sh']
 new_force=rg.realized_right(T,c['c'],c['model']['Rh'],c['W'],c['geo'])
 new_full=rg.realized_right(T,c['c'],c['model']['Rh'],np.eye(q),c['geo'])
 nforce=rg.right_bound(common,forcing['projected'],c['A_norm'])
 nresponse=rg.response_bound(direct_force,impulse_bounds,full['bound'],c['pw'],p) if valid else None
 comparisons=[abs(new_force['bound']-forcing['bound'])/max(1,forcing['bound']),abs(new_full['bound']-full['bound'])/max(1,full['bound']),abs(nforce['bound']-forcing['bound'])/max(1,forcing['bound'])]
 if nresponse:comparisons += [abs(nresponse['forcing_bound']-force),abs(nresponse['loop_bound']-loop),abs(nresponse['response_lhs']-(p['kappa']*force+gamma*loop))]
 return dict(full_gain=norm(error),full_gain_bound=full['bound'],forcing_exact=exact_force,forcing_bound=force,
             loop_exact_l1_bound=exact_loop,loop_bound=loop,certificate=bool(cert),population_premise=valid,decision_penalty_bound=cost,
             exact_projected_identity_error=max(full['identity_error'],forcing['identity_error']),
             production_comparison_error=max(comparisons),minimum_impulse_remainder_slack=float(min(remI-abs(exactI-linI))),
             minimum_total_bound_slack=min(full['bound']-norm(error),force-exact_force,loop-exact_loop),
             forcing_remainder_slack=forcing['remainder']-forcing['exact_remainder'],
             full_remainder_slack=full['remainder']-full['exact_remainder'])

def main():
 rows=[json.loads(x) for x in (BASE/'mpc_step12b/experiment/fitting_diagnostics.jsonl').read_text().splitlines()]
 pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
 configs={x['name']:x for x in st.core.plants()};cache={}
 for name,p in sorted({(r['plant'],r['p']) for r in rows}):cache[name,p]=build(configs[name],p,pops[f'{name}_p{p}'])
 # Materialize each compressed archive member once; do not decompress per fit.
 pri_archive=np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz');sup_archive=np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz')
 pri={'G_repair':pri_archive['G_repair']};sup={key:sup_archive[key] for key in ('G4','G5')};pri_archive.close();sup_archive.close()
 out=[];fail=[];maxident=maxnew=0.;minbound=minrem=1e100
 def inspect(z,label):
  nonlocal maxident,maxnew,minbound,minrem
  maxident=max(maxident,z['exact_projected_identity_error']);maxnew=max(maxnew,z['production_comparison_error'])
  minbound=min(minbound,z['minimum_total_bound_slack']);minrem=min(minrem,z['minimum_impulse_remainder_slack'],z['forcing_remainder_slack'],z['full_remainder_slack'])
  if z['minimum_total_bound_slack'] < -1e-8 or min(z['minimum_impulse_remainder_slack'],z['forcing_remainder_slack'],z['full_remainder_slack']) < -1e-8:fail.append(dict(label=label,kind='bound_violation'))
  if z['production_comparison_error']>1e-8:fail.append(dict(label=label,kind='implementation_difference'))
 for i,r in enumerate(rows):
  Gh=pri['G_repair'][r['source_index']] if r['scope']=='primary_saved_p4' else sup['G'+str(r['p'])][r['source_index']]
  z=evaluate(Gh,cache[r['plant'],r['p']]);inspect(z,i)
  actual=r['actual'];z.update(plant=r['plant'],p=r['p'],N=r['N'],rep=r['rep'],scope=r['scope'],source_index=r['source_index'],n_windows=r['n_windows'],actual=actual,actual_stable=actual['stable'])
  if z['certificate'] and not (actual['stable'] and actual['D']<pops[f"{r['plant']}_p{r['p']}"]['B2']):fail.append(dict(label=i,kind='certificate_contradiction'))
  if z['decision_penalty_bound'] is not None and actual['stable'] and actual['D']>z['decision_penalty_bound']+1e-8:fail.append(dict(label=i,kind='cost_bound_contradiction'))
  out.append(z)
  if (i+1)%2000==0:print('Audited saved fits',i+1,flush=True)
 rng=np.random.default_rng(2026102814);perts=[]
 for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
  c=cache[name,p];G=c['G'];m=c['model']
  for radius in [.01,.2]:
   for k in range(G.size):
    T=np.zeros_like(G);T.flat[k]=radius;z=evaluate(G+m['Rh']@T@m['Si'],c);inspect(z,f'basis_{name}_{radius}_{k}');perts.append(z)
  for radius in [1e-6,.001,.01,.05,.2,.5,1.]:
   for k in range(16):
    T=rng.normal(size=G.shape);T*=radius/norm(T);z=evaluate(G+m['Rh']@T@m['Si'],c);inspect(z,f'random_{name}_{radius}_{k}');perts.append(z)
 groups=[]
 for scope,name,p in [('primary_saved_p4','coupled_a0.85_v1',4),('supplement_matched_p5','coupled_a0.85_v10',5)]:
  for N in [64,256,1024,8192]:
   r=[x for x in out if x['scope']==scope and x['plant']==name and x['p']==p and x['N']==N]
   groups.append(dict(plant=name,p=p,N=N,total=len(r),new_projected_response_certificate=sum(x['certificate'] for x in r)))
 audits=[x['audit'] for x in cache.values()]
 for a in audits:
  if a['direct_tail_partial']>a['analytic_tail']+1e-12 or a['covariance_energy_expansion_error']>1e-8 or a['forcing_psd_diagonal_shift']!=0:fail.append(dict(case=a['plant'],kind='response_weight_audit'))
 result=dict(saved_fits=len(out),saved_unstable=sum(not r['actual_stable'] for r in out),controlled_perturbations=len(perts),failures=fail,
             max_projected_identity_error=maxident,max_production_comparison_error=maxnew,minimum_total_bound_slack=minbound,minimum_remainder_slack=minrem,groups=groups,response_weight_audits=audits)
 (HERE/'learned_response_checks.json').write_text(json.dumps(out,separators=(',',':')))
 (HERE/'perturbation_checks.json').write_text(json.dumps(perts,separators=(',',':')))
 (HERE/'planner_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
if __name__=='__main__':main()
