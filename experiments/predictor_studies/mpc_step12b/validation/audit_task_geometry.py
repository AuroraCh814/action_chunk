"""Independent residual-normalized planner and task-score checks."""
from pathlib import Path
import os
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import json,importlib.util,numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=next(p for p in [ROOT.parent/'research_step12a/baseline/mpc_step11',ROOT.parent/'mpc_step11'] if p.exists())
def mod(n,p):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
core=mod('task_core',BASE/'experiment/step11_core.py');sg=mod('task_stat',ROOT/'statistics/dependent_gaussian.py');pb=mod('task_plan',ROOT/'planner/planner_bounds.py')
def planner(G,q):
 Z,U=G[:,:q],G[:,q:];return np.linalg.lstsq(np.vstack((U,np.eye(10))),np.vstack((-Z,np.zeros((10,q)))),rcond=None)[0]
def run():
 rng=np.random.default_rng(2026102714);records=[];fails=[]
 for config,p in [(x,4) for x in core.plants()]+[(x,5) for x in core.plants() if x['name']=='coupled_a0.85_v10']:
  model=sg.add_task_geometry(sg.build(config,p),pb);c=model['planner_constants'];G=model['G'];q=model['q'];d=model['d'];H=10
  F0=planner(G,q);B=model['Rh'];W2=model['Sh'][:q,:q];Shinv=model['Si'];J=model['task_J']
  max_identity=max_derivative=max_variance=0.;boundcases=0;minslack=1e100;min_refined_slack=1e100
  rc=pb.refined_normalized_constants(c,B)
  for radius in [1e-5,.001,.01,.05,.1,.5]:
   for _ in range(8):
    T=rng.normal(size=G.shape);T*=radius/np.linalg.norm(T,'fro')
    raw=B@T@Shinv;Fh=planner(G+raw,q)
    exact=(Fh[0]-F0[0])@W2
    linear=J@T.ravel()
    z=G+1j*1e-24*raw;Z,U=z[:,:q],z[:,q:]
    derivative=(-np.linalg.solve(np.eye(H)+U.T@U,U.T@Z))[0].imag/1e-24@W2
    max_derivative=max(max_derivative,float(np.max(abs(linear-derivative))))
    rem=pb.normalized_remainder_radius(radius,c,B)
    uni=pb.normalized_uniform_bound(radius,c,B)['bound']
    if np.linalg.norm(exact)>uni+1e-10:fails.append(dict(plant=config['name'],p=p,kind='uniform_bound',radius=radius))
    if rem is not None:
     slack=rem-float(np.linalg.norm(exact-linear));minslack=min(minslack,slack);boundcases+=1
     if slack<-1e-10:fails.append(dict(plant=config['name'],p=p,kind='remainder',radius=radius,slack=slack))
    refined=pb.refined_normalized_remainder_radius(radius,c,B,rc)
    if refined is not None:
     slack=refined-float(np.linalg.norm(exact-linear));min_refined_slack=min(min_refined_slack,slack)
     if slack<-1e-10:fails.append(dict(plant=config['name'],p=p,kind='refined_remainder',radius=radius,slack=slack))
  sample=rng.normal(size=(11,d+H));CN=sample[:,d:].T@sample[:,:d]/len(sample)
  N=64;gam=[model['transform']@sg.raw_cov(config,model['items'],k)@model['transform'].T for k in range(N)]
  for j,row in enumerate(J):
   D=row.reshape(H,d);M=np.zeros((d+H,d+H));M[:d,d:]=D.T/2;M[d:,:d]=D/2
   actual=np.einsum('ni,ij,nj->',sample,M,sample)/len(sample)
   max_identity=max(max_identity,abs(actual-(J@CN.ravel())[j]))
   direct=2*sum((N if k==0 else 2*(N-k))*np.trace(M@g@M@g.T) for k,g in enumerate(gam))/(N*N)
   fast=sg.variance_from_parts(model,model['task_stats'][j],N)
   max_variance=max(max_variance,abs(direct-fast))
  records.append(dict(plant=config['name'],p=p,perturbations=48,applicable_remainder_checks=boundcases,
    minimum_remainder_slack=minslack,minimum_refined_remainder_slack=min_refined_slack,max_normalized_derivative_error=max_derivative,
    max_pointwise_task_score_error=max_identity,max_task_variance_error=max_variance))
 out=dict(records=records,failures=fails,total_perturbations=sum(x['perturbations'] for x in records),
   total_applicable_remainders=sum(x['applicable_remainder_checks'] for x in records),
   max_normalized_derivative_error=max(x['max_normalized_derivative_error'] for x in records),
   max_pointwise_task_score_error=max(x['max_pointwise_task_score_error'] for x in records),
   max_task_variance_error=max(x['max_task_variance_error'] for x in records))
 (HERE/'task_geometry_checks.json').write_text(json.dumps(out,indent=2));print({k:v for k,v in out.items() if k!='records'})
if __name__=='__main__':run()
