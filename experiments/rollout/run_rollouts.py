"""Step 18A.2. Fresh paired physical-time evaluation of saved learned controllers.

No training occurs in this script. All selected Step17B.3 fits are included.
Run from any directory with Python3, NumPy and SciPy installed.
"""
from pathlib import Path
import hashlib, json, time, csv, platform
import numpy as np
from scipy.stats import t as student_t

ROOT = Path(__file__).resolve().parent
NAMES = ['original', 'chunk', 'half', 'history', 'oracle_static']

def matrices(e, current, memory, oracle):
    """Independent phase-dependent state [x0,x1,previous y,previous u]."""
    n = len(current)
    A = np.array([[e,10.],[0.,2/3]])
    B = np.ones(2)
    Ms=[]; Qs=[]; Ks=[]; Ds=[]
    for phase in range(2):
        K = np.zeros((n,5,4))
        K[:,0,0] = current[:,0,0]
        if phase == 0: K[:,1,0] = current[:,0,0]
        else: K[:,1,2] = current[:,1,0]
        K[:,2,0] = current[:,0,0]/2
        K[:,3,0] = memory[:,0,0]
        K[:,3,2:4] = memory[:,0,1:3]
        K[:,4,0] = oracle
        M = np.zeros((n,5,4,4)); M[:,:,:2,:2] = A
        M[:,:,:2,:] += B[None,None,:,None]*K[:,:,None,:]
        M[:,:,2,0] = 1.; M[:,:,3,:] = K
        # Only current-observation feedback multiplies fresh measurement noise.
        g = K[:,:,0]
        G = np.zeros((n,5,4,3)); G[:,:,0,0]=1.; G[:,:,1,1]=1.
        G[:,:,:2,2] = g[:,:,None]*B; G[:,:,2,2]=1.; G[:,:,3,2]=g
        Q = G@G.swapaxes(-1,-2)
        Ms.append(M); Qs.append(Q); Ks.append(K); Ds.append(1.+g*g)
    return Ms,Qs,Ks,Ds

def interval(samples):
    n=samples.shape[0]; mean=samples.mean(axis=0)
    half=student_t.ppf(.975,n-1)*samples.std(axis=0,ddof=1)/np.sqrt(n)
    return mean,mean-half,mean+half

def run_case(index,e,fit,protocol,population):
    chosen=(fit['plant_index']==[1,3][index])
    reps=fit['replicate_index'][chosen]
    assert np.array_equal(reps,np.arange(200))
    F=fit['F_current'][chosen]; Fm=fit['F_memory'][chosen]
    n=len(F); r=protocol['evaluation_rollouts_per_fit']; T=protocol['physical_steps']
    oracle=next(row['static_witness_gain'] for row in population if row['e']==e and row['beta']==1.)
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([protocol['evaluation_rng']['base'],index])))
    x=np.zeros((n,r,5,2)); previous_y=np.zeros((n,r)); previous_u=np.zeros((n,r))
    planned_y=np.zeros((n,r)); totals=np.zeros((n,r,5))
    curves=np.empty((n,5,T//2)); exact_curves=np.empty_like(curves)
    Ms,Qs,Ks,Ds=matrices(e,F,Fm,oracle)
    cov=np.zeros((n,5,4,4)); exact_totals=np.zeros((n,5))
    examples=np.empty((T,5,4)) # x0,x1,y,u for first fit and first evaluation run
    started=time.time()
    for step in range(T):
        noise=rng.standard_normal((n,r,3))
        y=x[:,:,:,0]+noise[:,:,2,None]
        u=np.empty_like(y)
        u[:,:,0]=F[:,0,0,None]*y[:,:,0]
        if step%2==0:
            planned_y=y[:,:,1].copy()
            u[:,:,1]=F[:,0,0,None]*planned_y
        else:
            u[:,:,1]=F[:,1,0,None]*planned_y
        u[:,:,2]=(F[:,0,0,None]/2)*y[:,:,2]
        u[:,:,3]=Fm[:,0,0,None]*y[:,:,3]+Fm[:,0,1,None]*previous_y+Fm[:,0,2,None]*previous_u
        u[:,:,4]=oracle*y[:,:,4]
        totals += y*y+u*u
        examples[step,:,:2]=x[0,0]; examples[step,:,2]=y[0,0]; examples[step,:,3]=u[0,0]
        previous_y=y[:,:,3].copy(); previous_u=u[:,:,3].copy()
        old0=x[:,:,:,0].copy(); old1=x[:,:,:,1].copy()
        x[:,:,:,0]=e*old0+10.*old1+u+noise[:,:,0,None]
        x[:,:,:,1]=(2/3)*old1+u+noise[:,:,1,None]
        ph=step%2; K=Ks[ph]
        exact_totals += cov[:,:,0,0]+np.einsum('nci,ncij,ncj->nc',K,cov,K)+Ds[ph]
        M=Ms[ph]; cov=M@cov@M.swapaxes(-1,-2)+Qs[ph]
        if ph==1:
            curves[:,:,step//2]=totals.mean(axis=1)/(step+1)
            exact_curves[:,:,step//2]=exact_totals/(step+1)
        if (step+1)%500==0:
            print(f'endpoint {index}, completed {step+1}/{T} physical steps in {time.time()-started:.1f}s',flush=True)
    assert np.isfinite(curves).all()
    np.savez_compressed(ROOT/'data'/f'rollout_case{index}.npz',
        time=np.arange(2,T+1,2),cluster_mean_cost=curves,exact_finite_mean_cost=exact_curves,
        final_trial_cost=totals/T,example_state_output_action=examples,
        replicate_index=reps,oracle_gain=oracle,controller_names=np.array(NAMES))
    rows=[]; endpoints={}; validation={}
    for j,name in enumerate(NAMES):
        m,lo,hi=interval(curves[:,j]); error=curves[:,j,-1]-exact_curves[:,j,-1]
        em,elo,ehi=interval(error)
        validation[name]={'simulation_minus_exact_finite_mean':float(em),'mc_error_pointwise_95_interval':[float(elo),float(ehi)],'exact_finite_mean':float(exact_curves[:,j,-1].mean())}
        endpoints[name]={'mean':float(m[-1]),'pointwise_95_interval':[float(lo[-1]),float(hi[-1])]}
        for q,t in enumerate(range(2,T+1,2)):
            rows.append(dict(case=index,e=e,metric='cost',controller=name,time=t,mean=m[q],lower=lo[q],upper=hi[q],exact_mean=exact_curves[:,j,q].mean()))
        if j!=1:
            diff=curves[:,j]-curves[:,1]; m,lo,hi=interval(diff)
            endpoints[name+'_minus_chunk']={'mean':float(m[-1]),'pointwise_95_interval':[float(lo[-1]),float(hi[-1])]}
            for q,t in enumerate(range(2,T+1,2)):
                rows.append(dict(case=index,e=e,metric='paired_difference',controller=name,time=t,mean=m[q],lower=lo[q],upper=hi[q],exact_mean=(exact_curves[:,j,q]-exact_curves[:,1,q]).mean()))
    return rows,dict(case=index,e=e,n_training_clusters=n,rollouts_per_cluster=r,physical_steps=T,
        oracle_gain=oracle,endpoints=endpoints,monte_carlo_validation=validation,elapsed_seconds=time.time()-started)

def main():
    protocol_path=ROOT/'protocol.json'; protocol=json.loads(protocol_path.read_text())
    (ROOT/'data').mkdir(exist_ok=True)
    source=ROOT.parent/'inputs/selected_fits.npz'
    assert hashlib.sha256(source.read_bytes()).hexdigest()==protocol['selected_fits_sha256']
    fit=np.load(source); population=json.loads((ROOT.parent/'inputs/population_results.json').read_text())
    assert len(fit['N'])==400 and np.all(fit['N']==65536)
    rows=[]; cases=[]
    for i,e in enumerate([0.,1/3]):
        rr,case=run_case(i,e,fit,protocol,population); rows+=rr;cases.append(case)
    with (ROOT/'data/curves.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary={'step':'18A.2','protocol_sha256':hashlib.sha256(protocol_path.read_bytes()).hexdigest(),
        'script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'numpy_version':np.__version__,
        'python':platform.python_version(),'cases':cases}
    (ROOT/'results.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
