"""Step 13: frozen matched-memory experiment and explicit external OLS bridge.

A new stationary exploration trajectory is shared across all budgets and arms in
one replicate. Learned innovations parameters see only observed y/u, never the
true plant. Plant quantities enter data generation and exact audit evaluation.
"""
from pathlib import Path
import os
for _key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[_key] = '1'
import sys, json, time, hashlib, argparse, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
from scipy.signal import lfilter
from scipy.linalg import solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = Path(__file__).resolve().parents[3] / 'predictor_studies' / 'mpc_step11' / 'experiment'
sys.path.insert(0,str(BASE)); import step11_core as core
sys.path.insert(0,str(ROOT/'theory')); import controller
sys.path.insert(0,str(ROOT/'identification')); import innovations_id

H=10; Q=20; ORDER=2
BUDGETS=(64,256,1024,8192,65536)
REPS=200
MASTER_SEED=20261029013
IMPLEMENTATION_SEED=202610290130
CONFIGS=core.plants()
ARX_ITEMS=[('y',-j) for j in range(1,Q+1)]+[('u',-j) for j in range(1,Q+1)]+[('y',0)]
BRIDGE_ITEMS=[('y',j) for j in range(-3,1)]+[('u',j) for j in range(-3,0)]+[('u',j) for j in range(H)]+[('y',j) for j in range(1,H+1)]
CODE_FILES=('experiment/run_step13.py','theory/controller.py','identification/innovations_id.py')


def sha(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def serial(x):
    if isinstance(x,np.ndarray): return x.tolist()
    if isinstance(x,(np.integer,np.floating,np.bool_)): return x.item()
    if isinstance(x,dict): return {k:serial(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [serial(v) for v in x]
    return x

def atomic_json(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(serial(obj),separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(path)


def load_release(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if data['base_step11_sha256']!=sha(BASE/'step11_core.py'):
        raise RuntimeError('Shared plant definitions differ from the experiment manifest.')
    if data['protocol_sha256']!=sha(ROOT/'protocol.json'):
        raise RuntimeError('Protocol changed after release.')
    recorded=data.get('code_sha256',{})
    for name in CODE_FILES:
        if recorded.get(name)!=sha(ROOT/name):
            raise RuntimeError('Code changed or absent in release: '+name)
    return dict(release_sha256=sha(path),protocol_sha256=data['protocol_sha256'],code_sha256=recorded,
                release_file=path.name,base_step11_sha256=sha(BASE/'step11_core.py'))


def trajectory(config,ci,rep,Bmax=BUDGETS[-1],master_seed=MASTER_SEED):
    """Exact physical recurrence implemented through diagonal scalar filters."""
    rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([master_seed,ci,rep])))
    A,B,C,W,V=core.matrices(config); T=Bmax+H+3
    Ptr=solve_discrete_lyapunov(A,W+B@B.T)
    x0=np.linalg.cholesky(Ptr)@rng.standard_normal(len(A))
    u=rng.standard_normal(T)
    process=rng.standard_normal((T,len(A)))@np.linalg.cholesky(W).T
    measurement=np.sqrt(V.item())*rng.standard_normal(T)
    vals,Z=np.linalg.eig(A)
    if np.max(abs(vals.imag))>1e-12 or np.max(abs(Z.imag))>1e-12:
        raise ValueError('Fixed-plant fast generator requires a real eigensystem.')
    vals,Z=vals.real,Z.real
    drive=(process+u[:,None]*B[:,0])@np.linalg.inv(Z).T
    z0=np.linalg.solve(Z,x0)
    states=np.column_stack([lfilter([0.,1.],[1.,-v],drive[:,j],zi=[z0[j]])[0]
                            for j,v in enumerate(vals)])@Z.T
    y=states@C.ravel()+measurement
    x=x0.copy();err=0.
    for t in range(min(256,T)):
        err=max(err,float(np.max(abs(x-states[t]))))
        x=A@x+B[:,0]*u[t]+process[t]
    return y,u,dict(seed_entropy=[master_seed,ci,rep],raw_length=T,
        initial_state=x0,first_process=process[:256],first_measurement=measurement[:256],
        generation_recurrence_max_error=err,output_sha256=hashlib.sha256(y.tobytes()).hexdigest(),
        input_sha256=hashlib.sha256(u.tobytes()).hexdigest())


def lag_scatters(y,u,items,start,stops):
    """Exact unnormalized sums via grouped lag products and boundary shifts.

    For each stop, returns sum_{t=start}^{stop-1} f[t] f[t]'. No independence
    approximation is used; overlapping observations retain their actual values.
    """
    groups={}
    for i,(vi,oi) in enumerate(items):
        for j in range(i,len(items)):
            vj,oj=items[j]
            if vi==vj: a,b=sorted((oi,oj));v,w=vi,vj
            elif vi=='y': a,b,v,w=oi,oj,vi,vj
            else: a,b,v,w=oj,oi,vj,vi
            groups.setdefault((v,w,b-a),[]).append((i,j,a))
    data={'y':y,'u':u};out={stop:np.zeros((len(items),len(items))) for stop in stops}
    for (v,w,lag),entries in groups.items():
        a0=min(e[2] for e in entries);lo=start+a0
        x,z=data[v],data[w]
        for stop in stops:
            hi=stop+a0;base=float(np.dot(x[lo:hi],z[lo+lag:hi+lag]))
            for i,j,a in entries:
                shift=a-a0
                correction=float(np.dot(x[hi:hi+shift],z[hi+lag:hi+lag+shift])-
                                 np.dot(x[lo:lo+shift],z[lo+lag:lo+lag+shift])) if shift else 0.
                out[stop][i,j]=out[stop][j,i]=base+correction
    return out


def arx_scatters(y,u,budgets=BUDGETS):
    stops=[b+H+3 for b in budgets];ss=lag_scatters(y,u,ARX_ITEMS,Q,stops)
    return {b:ss[b+H+3]/(b+H+3-Q) for b in budgets}


def bridge_scatters(y,u,budgets=BUDGETS):
    stops=[b+3 for b in budgets];ss=lag_scatters(y,u,BRIDGE_ITEMS,3,stops)
    return {b:ss[b+3] for b in budgets}


def bridge_for_p(master,y,u,p):
    if p==4:return master
    if p!=1:raise ValueError('Frozen bridge histories are 1 and 4.')
    idx=[3]+list(range(7,7+2*H))
    t=np.arange(3)
    extra=np.column_stack([y[t]]+[u[t+j] for j in range(H)]+[y[t+j] for j in range(1,H+1)])
    return master[np.ix_(idx,idx)]+extra.T@extra


def failed(kind,exc):
    return dict(status=kind,stable=False,J=None,rho=None,error_type=type(exc).__name__,error=str(exc))


def clean_evaluation(ev):
    if ev['stable'] and not np.isfinite(ev['J']):
        raise FloatingPointError('Stable evaluation has nonfinite cost.')
    ev['status']='stable' if ev['stable'] else 'unstable'
    return ev


def evaluate_matched(config,model):
    out={}
    for memory in ('reset','carry'):
        for h in (1,2):
            key=f'{memory}_h{h}'
            try:out[key]=clean_evaluation(controller.evaluate(config,model,memory,h,H=H))
            except Exception as exc:out[key]=failed('evaluation_failed',exc)
    return out


def run_one(task):
    ci,rep,freeze=task;config=CONFIGS[ci];start=time.time()
    dest=HERE/'replicates'/f'c{ci:02d}_r{rep:03d}'
    jpath=dest.with_suffix('.json');npath=dest.with_suffix('.npz')
    if jpath.exists() and npath.exists():
        obj=json.loads(jpath.read_text())
        if obj['metadata']['release_sha256']!=freeze['release_sha256']:
            raise RuntimeError('Refusing cached replicate from another release.')
        return dict(case_index=ci,rep=rep,cached=True)
    y,u,meta=trajectory(config,ci,rep)
    arx=arx_scatters(y,u);bridge=bridge_scatters(y,u)
    arrays={'prefix_outputs':y[:256],'prefix_inputs':u[:256],
        'initial_state':meta.pop('initial_state'),'first_process':meta.pop('first_process'),
        'first_measurement':meta.pop('first_measurement'),'budgets':np.asarray(BUDGETS),
        'arx_mean_scatter':np.asarray([arx[b] for b in BUDGETS]),
        'bridge_p4_scatter':np.asarray([bridge[b] for b in BUDGETS])}
    rows=[]
    for budget in BUDGETS:
        row=dict(plant=config['name'],case_index=ci,rep=rep,B=budget,raw_prefix_length=budget+H+3,
                 arx_rows=budget+H+3-Q,controllers={},innovations_fit={})
        try:
            S=arx[budget]
            model=innovations_id.fit_from_cov(S[:-1,:-1],S[-1,:-1],S[-1,-1],q=Q,n=ORDER,n_samples=row['arx_rows'])
            for k in ('A','B','C','K'):
                if not np.all(np.isfinite(model[k])):raise FloatingPointError('Nonfinite innovations '+k)
                arrays.setdefault('model_'+k,[]).append(model[k])
            row['innovations_fit']=dict(status='ok',diagnostics=model['diagnostics'])
            row['controllers'].update(evaluate_matched(config,model))
        except Exception as exc:
            row['innovations_fit']=dict(status='fit_failed',error_type=type(exc).__name__,error=str(exc))
            for k,shape in (('A',(ORDER,ORDER)),('B',(ORDER,1)),('C',(1,ORDER)),('K',(ORDER,1))):
                arrays.setdefault('model_'+k,[]).append(np.full(shape,np.nan))
            for memory in ('reset','carry'):
                for h in (1,2):row['controllers'][f'{memory}_h{h}']=failed('fit_failed',exc)
        row['bridge_fits']={}
        for p in (1,4):
            scatter=bridge_for_p(bridge[budget],y,u,p);d=2*p-1+H
            gram,cross=scatter[:d,:d],scatter[d:,:d]
            try:
                G=np.linalg.solve(gram,cross.T).T;F=core.planner(G,2*p-1)
                if not np.all(np.isfinite(F)):raise FloatingPointError('Nonfinite bridge planner.')
                row['bridge_fits'][f'p{p}']=dict(status='ok',rows=budget+4-p,
                    gram_condition=float(np.linalg.cond(gram)),
                    normal_residual=float(np.linalg.norm(G@gram-cross)/max(1.,np.linalg.norm(cross))))
                for h in (1,2):
                    try:ev=clean_evaluation(core.stationary(config,F,p,h,mechanism=False))
                    except Exception as exc:ev=failed('evaluation_failed',exc)
                    row['controllers'][f'bridge_p{p}_h{h}']=ev
            except Exception as exc:
                G=np.full((H,d),np.nan);F=np.full((H,2*p-1),np.nan)
                row['bridge_fits'][f'p{p}']=dict(status='fit_failed',rows=budget+4-p,error=str(exc))
                for h in (1,2):row['controllers'][f'bridge_p{p}_h{h}']=failed('fit_failed',exc)
            arrays.setdefault(f'bridge_G_p{p}',[]).append(G)
            arrays.setdefault(f'bridge_F_p{p}',[]).append(F)
        rows.append(row)
    meta['prefix_hashes']={str(b):dict(outputs=hashlib.sha256(y[:b+H+3].tobytes()).hexdigest(),
                                    inputs=hashlib.sha256(u[:b+H+3].tobytes()).hexdigest()) for b in BUDGETS}
    meta.update(freeze,elapsed_seconds=time.time()-start)
    obj=dict(plant=config['name'],case_index=ci,rep=rep,metadata=meta,rows=rows)
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=npath.with_suffix('.tmp.npz');np.savez_compressed(tmp,**{k:np.asarray(v) for k,v in arrays.items()});tmp.replace(npath)
    atomic_json(jpath,obj)
    return dict(case_index=ci,rep=rep,seconds=meta['elapsed_seconds'],
                generation_error=meta['generation_recurrence_max_error'])


def check_implementation():
    start=time.time();y,u,meta=trajectory(CONFIGS[0],0,999,Bmax=1024,master_seed=IMPLEMENTATION_SEED)
    bs=(64,256,1024);arx=arx_scatters(y,u,bs);bridge=bridge_scatters(y,u,bs)
    worst=0.;fitworst=0.;checks=0;fails=[]
    for budget in bs:
        t=np.arange(Q,budget+H+3)
        rows=np.column_stack([y[t-j] for j in range(1,Q+1)]+[u[t-j] for j in range(1,Q+1)]+[y[t]])
        direct=rows.T@rows/len(t)
        error=float(np.max(abs(direct-arx[budget]))/max(1.,np.max(abs(direct))))
        worst=max(worst,error);checks+=1
        if error>2e-12:fails.append(dict(kind='ARXscatter',B=budget,error=error))
        m1=innovations_id.fit(u[:budget+H+3],y[:budget+H+3],q=Q,n=ORDER)
        m2=innovations_id.fit_from_cov(arx[budget][:-1,:-1],arx[budget][-1,:-1],arx[budget][-1,-1],q=Q,n=ORDER,n_samples=len(t))
        # SVD signs/basis may differ; compare input-output Markov parameters.
        for k in range(6):
            z1=m1['C']@np.linalg.matrix_power(m1['A'],k)@np.hstack((m1['B'],m1['K']))
            z2=m2['C']@np.linalg.matrix_power(m2['A'],k)@np.hstack((m2['B'],m2['K']))
            fitworst=max(fitworst,float(np.max(abs(z1-z2))))
        for p in (1,4):
            t=np.arange(p-1,budget+3)
            rows=np.column_stack([y[t+j] for j in range(-p+1,1)]+[u[t+j] for j in range(-p+1,0)]+
                                 [u[t+j] for j in range(H)]+[y[t+j] for j in range(1,H+1)])
            direct=rows.T@rows;calc=bridge_for_p(bridge[budget],y,u,p)
            error=float(np.max(abs(direct-calc))/max(1.,np.max(abs(direct))))
            worst=max(worst,error);checks+=1
            if error>2e-12:fails.append(dict(kind='bridge_scatter',B=budget,p=p,error=error))
    if fitworst>1e-7:fails.append(dict(kind='fit_equivalence',error=fitworst))
    if meta['generation_recurrence_max_error']>1e-11:fails.append(dict(kind='generator',error=meta['generation_recurrence_max_error']))
    # Timing only one independent implementation replicate, saved separately.
    out=dict(held_out_training_run=False,implementation_seed=[IMPLEMENTATION_SEED,0,999],
        explicit_window_checks=checks,max_relative_scatter_error=worst,max_fit_markov_error=fitworst,
        generation_recurrence_max_error=meta['generation_recurrence_max_error'],failures=fails,
        elapsed_seconds=time.time()-start)
    atomic_json(HERE/'implementation_checks.json',out)
    if fails:raise AssertionError(fails)
    return out


def run_population():
    rows=[]
    for config in CONFIGS:
        models={'oracle':controller.oracle_model(config),'q20_population':innovations_id.population(config,q=Q,n=ORDER)}
        row=dict(plant=config['name'],models={})
        for name,model in models.items():
            ev=evaluate_matched(config,model)
            record=dict(controllers=ev)
            if name=='oracle':
                record['Jstar']=model['Jstar'];record['corrected_controllers']={}
                for memory in ('reset','carry'):
                    for h in (1,2):
                        record['corrected_controllers'][f'{memory}_h{h}']=clean_evaluation(controller.evaluate(config,model,memory,h,H=H,terminal=model['terminal']))
            else:record['fit_diagnostics']=model['diagnostics']
            row['models'][name]=record
        rows.append(row)
    atomic_json(HERE/'population_diagnostics.json',dict(H=H,q=Q,order=ORDER,training=False,rows=rows))
    return dict(plants=len(rows),path=str(HERE/'population_diagnostics.json'))


def combine():
    rows=[];metas=[];missing=[]
    for ci in range(len(CONFIGS)):
        for rep in range(REPS):
            path=HERE/'replicates'/f'c{ci:02d}_r{rep:03d}.json'
            if not path.exists():missing.append([ci,rep]);continue
            obj=json.loads(path.read_text());rows.extend(obj['rows']);metas.append({k:v for k,v in obj.items() if k!='rows'})
    tmp=HERE/'learned_performance.jsonl.tmp'
    with tmp.open('w') as f:
        for row in rows:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    tmp.replace(HERE/'learned_performance.jsonl');atomic_json(HERE/'trajectory_records.json',metas)
    evs=[ev for r in rows for ev in r['controllers'].values()]
    counts={key:sum(e.get('status')==key for e in evs) for key in ('stable','unstable','fit_failed','evaluation_failed')}
    checks=dict(completed_trajectories=len(metas),expected_trajectories=len(CONFIGS)*REPS,
        budget_rows=len(rows),expected_budget_rows=len(CONFIGS)*REPS*len(BUDGETS),
        controller_evaluations=len(evs),expected_controller_evaluations=len(CONFIGS)*REPS*len(BUDGETS)*8,
        missing=missing,status_counts=counts,
        innovations_fitting_failures=sum(r['innovations_fit']['status']=='fit_failed' for r in rows),
        bridge_fitting_failures=sum(v['status']=='fit_failed' for r in rows for v in r['bridge_fits'].values()),
        max_generation_error=max([m['metadata']['generation_recurrence_max_error'] for m in metas],default=0.),
        max_lyapunov_residual=max([e.get('lyapunov_residual',0.) or 0. for e in evs],default=0.))
    atomic_json(HERE/'run_checks.json',checks)
    return checks


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--preflight',action='store_true')
    ap.add_argument('--population',action='store_true')
    ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--release',default=str(ROOT/'experiment_manifest.json'))
    ap.add_argument('--combine',action='store_true')
    args=ap.parse_args()
    if args.preflight:print('CHECK',json.dumps(check_implementation()),flush=True);return
    if args.population:print('POPULATION',json.dumps(run_population()),flush=True);return
    if args.combine:print('FINAL',json.dumps(combine()),flush=True);return
    freeze=load_release(args.release)
    print('FROZEN_RELEASE',json.dumps(freeze),flush=True)
    print('CHECK',json.dumps(check_implementation()),flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[pool.submit(run_one,(ci,rep,freeze)) for ci in range(len(CONFIGS)) for rep in range(REPS)]
        for i,future in enumerate(as_completed(jobs),1):
            try: print('DONE',i,json.dumps(future.result()),flush=True)
            except Exception:
                (HERE/'unexpected_failure.txt').write_text(traceback.format_exc());raise
    print('FINAL',json.dumps(combine()),flush=True)

if __name__=='__main__':main()
