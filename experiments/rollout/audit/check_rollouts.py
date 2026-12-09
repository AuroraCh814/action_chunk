"""Independent Step18A.2 audit of trajectories, finite-time costs and limiting costs."""
from pathlib import Path
import json
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.stats import t
ROOT=Path(__file__).resolve().parent
TARGET=ROOT.parent
P=json.loads((TARGET/'protocol.json').read_text())
FIT=np.load(TARGET.parent/'inputs/selected_fits.npz')
ARCH=json.loads((TARGET.parent/'inputs/archived_controller_results.json').read_text())
POP=json.loads((TARGET.parent/'inputs/population_results.json').read_text())
REPORT=[]

def independent_finite(e,fc,fm,oracle,T):
 n=len(fc);A=np.array([[e,10],[0,2/3]]);B=np.ones((2,1));C=np.array([[1.,0.]])
 out=np.zeros((n,5,T//2)); limiting=np.zeros((n,5)); totals=np.zeros((n,5))
 # Static methods use an independent two-dimensional covariance recurrence.
 for col,k in [(0,fc[:,0,0]),(2,fc[:,0,0]/2),(4,np.full(n,oracle))]:
  M=A[None]+B[None]*k[:,None,None]*C[None]
  Q=np.eye(2)[None]+B@B.T*k[:,None,None]**2
  S=np.zeros((n,2,2))
  for q in range(T):
   totals[:,col]+=(1+k*k)*(S[:,0,0]+1)
   S=M@S@M.swapaxes(-1,-2)+Q
   if q%2:out[:,col,q//2]=totals[:,col]/(q+1)
  limiting[:,col]=(1+k*k)*(S[:,0,0]+1)
 # Chunk methods propagate only between even decision epochs.
 f0=fc[:,0,0];f1=fc[:,1,0]
 M0=A[None]+B[None]*f0[:,None,None]*C[None]
 M2=A[None]@M0+B[None]*f1[:,None,None]*C[None]
 D=A[None]@B[None]*f0[:,None,None]+B[None]*f1[:,None,None]
 Q=np.eye(2)[None]+A@A.T+D@D.swapaxes(-1,-2)
 S=np.zeros((n,2,2))
 for q in range(T//2):
  S1=M0@S@M0.swapaxes(-1,-2)+np.eye(2)[None]+B@B.T*f0[:,None,None]**2
  j0=(1+f0*f0)*(S[:,0,0]+1);j1=S1[:,0,0]+1+f1*f1*(S[:,0,0]+1)
  totals[:,1]+=j0+j1;out[:,1,q]=totals[:,1]/(2*q+2)
  S=M2@S@M2.swapaxes(-1,-2)+Q
 limiting[:,1]=(j0+j1)/2
 # History methods retain an explicit [x;previous y;previous u] realization.
 ky,ko,ku=fm[:,0,0],fm[:,0,1],fm[:,0,2]
 K=np.column_stack([ky,np.zeros(n),ko,ku]);M=np.zeros((n,4,4));M[:,:2,:2]=A
 M[:,:2]+=B[None]*K[:,None];M[:,2,0]=1;M[:,3]=K
 L=np.zeros((n,4,3));L[:,:2,:2]=np.eye(2);L[:,:2,2]=B.ravel()[None]*ky[:,None];L[:,2,2]=1;L[:,3,2]=ky
 Q=L@L.swapaxes(-1,-2);S=np.zeros((n,4,4))
 for q in range(T):
  js=S[:,0,0]+np.sum((K[:,None]@S).squeeze(1)*K,axis=1)+1+ky*ky
  totals[:,3]+=js;S=M@S@M.swapaxes(-1,-2)+Q
  if q%2:out[:,3,q//2]=totals[:,3]/(q+1)
 limiting[:,3]=js
 return out,limiting

def independent_path(e,fc,fm,oracle,T,case):
 # Each controller's scalar state update is replaced by one linear realization.
 z=np.zeros((5,4));records=[]
 rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([P['evaluation_rng']['base'],case])))
 for q in range(T):
  w0,w1,v=rng.standard_normal((200,64,3))[0,0]
  obs=z[:,0]+v
  Ks=np.array([[fc[0,0],0,0,0],[fc[0,0],0,0,0] if q%2==0 else [0,0,fc[1,0],0],
               [fc[0,0]/2,0,0,0],[fm[0,0],0,fm[0,1],fm[0,2]],[oracle,0,0,0]])
  u=np.sum(Ks*z,axis=1)+Ks[:,0]*v
  records.append(np.column_stack([z[:,:2],obs,u]))
  A=np.array([[e,10],[0,2/3]])
  for j in range(5):
   M=np.zeros((4,4));M[:2,:2]=A;M[:2]+=np.ones((2,1))*Ks[j];M[2,0]=1;M[3]=Ks[j]
   G=np.array([[1,0,Ks[j,0]],[0,1,Ks[j,0]],[0,0,1],[0,0,Ks[j,0]]])
   z[j]=M@z[j]+G@np.array([w0,w1,v])
 return np.stack(records)

for case,e in enumerate([0.,1/3]):
 chosen=FIT['plant_index']==[1,3][case];fc=FIT['F_current'][chosen];fm=FIT['F_memory'][chosen]
 data=np.load(TARGET/f'data/rollout_case{case}.npz'); oracle=float(data['oracle_gain']);T=P['physical_steps']
 assert len(fc)==200 and np.array_equal(FIT['replicate_index'][chosen],np.arange(200))
 finite,limit=independent_finite(e,fc,fm,oracle,T)
 exacterror=float(np.max(abs(finite-data['exact_finite_mean_cost'])))
 path=independent_path(e,fc[0],fm[0],oracle,T,case)
 patherror=float(np.max(abs(path-data['example_state_output_action'])))
 rr=[r for r in ARCH if r['plant_index']==[1,3][case] and r['N']==65536]
 rr.sort(key=lambda r:r['replicate'])
 arch=np.array([[r['J_original'],r['J_chunk'],r['J_half'],r['J_memory'],next(p['J_static_upper'] for p in POP if p['beta']==1 and p['e']==e)] for r in rr])
 limiterror=float(np.max(abs(limit-arch)))
 clustererror=float(np.max(abs(data['final_trial_cost'].mean(axis=1)-data['cluster_mean_cost'][:,:,-1])))
 assert exacterror<1e-8 and patherror<1e-9 and limiterror<1e-8 and clustererror<1e-9
 summary=json.loads((TARGET/'results.json').read_text())['cases'][case]
 intervalerror=0.
 for j,name in enumerate(data['controller_names']):
  x=data['final_trial_cost'].mean(axis=1)[:,j];m=x.mean();h=t.ppf(.975,199)*x.std(ddof=1)/np.sqrt(200)
  ref=summary['endpoints'][str(name)]
  intervalerror=max(intervalerror,abs(m-ref['mean']),np.max(abs(np.array([m-h,m+h])-ref['pointwise_95_interval'])))
  if j!=1:
   x=x-data['final_trial_cost'].mean(axis=1)[:,1];m=x.mean();h=t.ppf(.975,199)*x.std(ddof=1)/np.sqrt(200)
   ref=summary['endpoints'][str(name)+'_minus_chunk']
   intervalerror=max(intervalerror,abs(m-ref['mean']),np.max(abs(np.array([m-h,m+h])-ref['pointwise_95_interval'])))
 assert intervalerror<1e-9
 REPORT.append({'case':case,'e':e,'all_200_fits_in_order':True,'finite_covariance_max_abs_error':exacterror,'independent_4d_pathwise_max_abs_error':patherror,'longrun_stage_cost_max_abs_error_vs_archived':limiterror,'final_cluster_aggregation_max_abs_error':clustererror,'reported_endpoint_intervals_max_abs_error':float(intervalerror),'status':'PASS'})
(ROOT/'rollout_audit.json').write_text(json.dumps({'step':'18A.2','cases':REPORT,'scope':'Independent pathwise replay of first fit/evaluation scenario, independent finite covariance recursion for all400 fits and all1000 reported times, all archived stationary costs, final clustered means and intervals. Pointwise approximate intervals are not simultaneous.'},indent=2)+'\n')
print(json.dumps(REPORT,indent=2))
