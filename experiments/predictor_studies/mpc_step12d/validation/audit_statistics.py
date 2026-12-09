"""Independent projected Gaussian event and response-certificate checks."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12c').exists():BASE=ROOT.parent
def mod(name,path):
 s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
new=mod('step12d_statistics_under_audit',ROOT/'statistics/response_confidence.py')
old_audit=mod('step12c_independent_variance_audit',BASE/'mpc_step12c/validation/audit_statistics.py')

def independent_confidence(model,N,delta):
 d,m=model['d'],model['m'];groups=model['groups']
 count=d*(d+1)//2+d*m+sum(len(g['selectors']) for g in groups.values());t=np.log(2*count/delta)
 gram=np.zeros((d,d));score=np.zeros((m,d))
 def radius(B):
  variance=old_audit.independent_variance(model,B,N)
  if variance < -1e-10:raise ValueError('Negative independent quadratic variance')
  return np.sqrt(2*max(0.,variance)*t)+2*model['K']*np.linalg.norm(B,2)*t/N
 for i in range(d):
  for j in range(i,d):
   B=np.zeros((d+m,d+m));B[i,j]+=.5;B[j,i]+=.5;gram[i,j]=gram[j,i]=radius(B)
 for i in range(m):
  for j in range(d):
   B=np.zeros((d+m,d+m));B[d+i,j]=B[j,d+i]=.5;score[i,j]=radius(B)
 rho=float(np.linalg.norm(gram,2));beta=float(np.linalg.norm(score,'fro'));norms={};details={}
 for name,g in groups.items():
  direct=float(np.linalg.norm([radius(B) for B in g['selectors']]))
  correction=np.linalg.norm(g['J'],2)*beta*rho/(1-rho) if rho<1 else None
  details[name]=dict(score_radius=direct,gram_correction=float(correction) if correction is not None else None)
  if correction is not None:norms[name]=direct+correction
 result=dict(N=N,union_count=count,gram_radius=rho,score_radius=beta,groups=details,criterion_ratio=None,certified=False)
 if rho>=1:return result
 b,s,l,a=(norms[k] for k in ['b','s','l','a']);muoptions=[model['geometry']['A_norm']]
 if s<1:muoptions.append(1/(1-s))
 if b<1:muoptions.append(1/(1-b)**2)
 mu=min(muoptions)
 def projected(prefix):
  q,x,j=(norms[prefix+k] for k in ['q','x','linear'])
  rem=a*q+(l+b*a)*mu*(x+b*q)
  return j+rem
 gain=projected('');force_direct=projected('forcing:')
 tau=model['response_weights']['tail_beta'];J=model['response_weights']['impulse_count']
 loop_direct=sum(projected(f'impulse_{j:03d}:') for j in range(J))+tau*gain
 p=model['pop'];force=min(force_direct,p['nu']*gain);loop=min(loop_direct,p['beta']*gain)
 ratio=p['kappa']*force/p['gap_sqrt']+loop
 result.update(full_gain_bound=gain,forcing_direct=force_direct,loop_direct=loop_direct,forcing_bound=force,loop_bound=loop,
               criterion_ratio=ratio,uniform_criterion_ratio=p['kappa']*p['nu']*gain/p['gap_sqrt']+p['beta']*gain,certified=bool(ratio<1),
               decision_penalty_upper=(np.sqrt(p['U'])+p['kappa']*force/(1-loop))**2 if loop<1 else None)
 return result

def main():
 resultfile=ROOT/'statistics/response_confidence_results.json';results=json.loads(resultfile.read_text())
 populations=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
 configs={x['name']:x for x in new.st.core.plants()};rng=np.random.default_rng(2026102815)
 out=[];fail=[];maxscore=maxrot=maxfast=maxdirect=maxdense=maxconf=0.;total=totalvar=totaldense=0
 for r in results:
  name,p=r['plant'],r['p'];pop=populations[f'{name}_p{p}'];model=new.build(configs[name],p,pop)
  d,m=model['d'],model['m'];dim=d+m
  model['_audit_covs']=[model['transform']@new.st.raw_cov(model['config'],model['items'],k)@model['transform'].T for k in range(model['base'])];model['_audit_sums']={}
  selectors=[];parts=[]
  for name0,g in model['groups'].items():
   maxrot=max(maxrot,float(np.max(abs(g['rotation'].T@g['rotation']-np.eye(len(g['rotation']))))))
   W=rng.normal(size=(19,dim));CN=W[:,d:].T@W[:,:d]/len(W);reference=g['rotated_map']@CN.ravel()
   for i,B in enumerate(g['selectors']):
    score=np.einsum('ni,ij,nj->',W,B,W)/len(W)
    maxscore=max(maxscore,float(abs(score-reference[i])));selectors.append(B);parts.append(g['parts'][i])
  total+=len(selectors)
  for N in [5,17,64]:
   direct=old_audit.direct_lag_variances(model,selectors,N);cached=np.array([new.st.variance_from_parts(model,s,N) for s in parts])
   maxdirect=max(maxdirect,float(np.max(abs(direct-cached))));totalvar+=len(parts)
  for N in [1,5,17,64,8192,r['checked_sufficient_window_count']]:
   fast=new.variances(model,N);scalar=np.array([new.st.variance_from_parts(model,s,N) for s in model['all_variance_parts']])
   maxfast=max(maxfast,float(np.max(abs(fast-scalar))))
  for N in [5,17]:
   stack=np.block([[model['transform']@new.st.raw_cov(model['config'],model['items'],j-i)@model['transform'].T for j in range(N)] for i in range(N)])
   for k in [0,len(selectors)//3,2*len(selectors)//3,len(selectors)-1]:
    B=np.kron(np.eye(N),selectors[k])/N;value=2*np.trace(B@stack@B@stack)
    expected=new.st.variance_from_parts(model,parts[k],N)
    maxdense=max(maxdense,abs(value-expected));totaldense+=1
  checks=[]
  for N in [8192 if p==4 else 8191,r['checked_sufficient_window_count']]:
   production=new.confidence(model,N,r['delta']);audit=independent_confidence(model,N,r['delta'])
   differences=[abs(production[k]-audit[k]) for k in ['gram_radius','score_radius']]
   if production['criterion_ratio'] is not None:
    for k in ['criterion_ratio','forcing_bound','loop_bound','full_gain_bound','uniform_criterion_ratio','decision_penalty_upper']:differences.append(abs(production[k]-audit[k]))
   for name0,g in audit['groups'].items():
    differences.append(abs(g['score_radius']-production['projection_bounds'][name0]['score_radius']))
    if g['gram_correction'] is not None:differences.append(abs(g['gram_correction']-production['projection_bounds'][name0]['gram_correction']))
   maxconf=max(maxconf,max(differences));checks.append({k:v for k,v in audit.items() if k!='groups'})
  if not checks[-1]['certified']:fail.append(dict(plant=name,kind='final_count_not_sufficient'))
  out.append(dict(plant=name,p=p,projected_selectors=len(selectors),union_count=model['union_count'],confidence_checks=checks))
  print(name,'independent Gaussian audit complete',flush=True)
 if max(maxscore,maxrot,maxfast,maxdirect,maxdense,maxconf)>1e-8:fail.append(dict(kind='numerical_discrepancy_above_tolerance'))
 summary=dict(records=out,failures=fail,projected_selector_checks=total,direct_lag_variance_checks=totalvar,dense_stack_checks=totaldense,
              maximum_pointwise_score_error=maxscore,maximum_rotation_error=maxrot,maximum_fast_variance_error=maxfast,
              maximum_direct_lag_variance_error=maxdirect,maximum_dense_stack_variance_error=maxdense,maximum_final_confidence_error=maxconf)
 (HERE/'statistics_checks.json').write_text(json.dumps(summary,indent=2));print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2))
if __name__=='__main__':main()
