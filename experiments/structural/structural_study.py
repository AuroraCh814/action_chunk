"""Frozen Step17B.3: one structural axis, full predictor learning, all outcomes."""
from pathlib import Path
from data_paths import result_path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
os.environ.setdefault('OMP_NUM_THREADS','1')
os.environ.setdefault('MKL_NUM_THREADS','1')
import csv,hashlib,json,time,platform,sys
from concurrent.futures import ProcessPoolExecutor
from fractions import Fraction
import numpy as np
import scipy
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import lstsq,solve_discrete_lyapunov
from scipy.signal import lfilter
from scipy.stats import beta as beta_distribution
from generalized_control import predictors,static_cost,chunk_cost,memory_cost,jsonable

ROOT=Path(__file__).resolve().parent
EXPECTED_SHA='280c59d9c89a372e1c86861bdccc8fdd7381ba60d3bc36274baf6d039734b88e'
CONTROLLERS=['original','chunk','half','memory']
SECONDARY=['chunk_beats_original','half_beats_chunk','memory_beats_chunk',
           'chunk_below_static_lower','chunk_above_static_upper','Gamma_unresolved',
           'advantage_resistant','advantage_removable']

def dump(path,value):path.write_text(json.dumps(jsonable(value),indent=2,allow_nan=True)+'\n')

def strict(a,b):
    return bool(np.isfinite(a) and np.isfinite(b) and b-a>1e-9*max(1.,abs(a),abs(b)))

def get_bounds(e_exact,beta):
    cases=json.loads((result_path('static_results.json')).read_text())['cases']
    key=str(Fraction(str(beta)))
    match=next(c for c in cases if c['e_exact']==e_exact and c['beta_exact']==key)
    # The static module already converts its exact rational enclosures outwards.
    lo=float(match['J_static_lower']);hi=float(match['J_static_upper'])
    assert lo<=float(Fraction(match['optimum_lower_exact']))
    assert hi>=float(Fraction(match['optimum_upper_exact']))
    assert hi-lo<=1e-10
    return lo,hi,match

def classify(out):
    valid={k:out['stable_'+k] and not out['unresolved_'+k] for k in CONTROLLERS}
    jo,jc,jh,jm=[out['J_'+k] for k in CONTROLLERS]
    lo,hi=out['J_static_lower'],out['J_static_upper']
    out['Delta']=jo-jc if np.isfinite(jo) and np.isfinite(jc) else None
    out['Gamma_lower']=lo-jc if np.isfinite(jc) else None
    out['Gamma_upper']=hi-jc if np.isfinite(jc) else None
    out['chunk_beats_original']=valid['chunk'] and valid['original'] and strict(jc,jo)
    out['half_beats_chunk']=valid['half'] and valid['chunk'] and strict(jh,jc)
    out['memory_beats_chunk']=valid['memory'] and valid['chunk'] and strict(jm,jc)
    out['chunk_below_static_lower']=valid['chunk'] and strict(jc,lo)
    out['chunk_above_static_upper']=valid['chunk'] and strict(hi,jc)
    out['Gamma_unresolved']=valid['chunk'] and not out['chunk_below_static_lower'] and not out['chunk_above_static_upper']
    out['advantage_resistant']=out['chunk_beats_original'] and out['chunk_below_static_lower']
    out['advantage_removable']=out['chunk_beats_original'] and out['chunk_above_static_upper']
    out['static_sign']=('resistant' if out['chunk_below_static_lower'] else
                        'removable' if out['chunk_above_static_upper'] else
                        'unresolved' if out['Gamma_unresolved'] else 'chunk_not_stable')
    if out['e']==0.:
        out['primary_event']=all(valid.values()) and strict(jm,jh) and strict(jh,jc) and strict(jc,jo)
    else:
        out['primary_event']=valid['original'] and valid['chunk'] and valid['memory'] and strict(jm,jc) and strict(jc,lo)
    return out

def evaluate(A,B,Fc,Fm,identity,lo,hi):
    out=dict(identity,J_static_lower=lo,J_static_upper=hi)
    values=[static_cost(A,B,float(Fc[0,0])),chunk_cost(A,B,float(Fc[0,0]),float(Fc[1,0])),
            static_cost(A,B,float(Fc[0,0]/2)),memory_cost(A,B,Fm[0])]
    matrices={}
    for name,(cost,rho,res,mat) in zip(CONTROLLERS,values):
        out['J_'+name]=float(cost);out['rho_'+name]=float(rho)
        out['stable_'+name]=bool(rho<1.);out['unresolved_'+name]=bool(abs(rho-1.)<=1e-10)
        out['lyapunov_residual_'+name]=res;matrices[name]=mat
    return classify(out),matrices

def fit_predictor(X,Y,history_dim):
    scales=np.sqrt(np.mean(X*X,axis=0))
    assert np.all(scales>0)
    scaled,_,rank,sv=lstsq(X/scales,Y,cond=None,lapack_driver='gelsd',check_finite=False)
    coef=scaled/scales[:,None];G=coef.T;Gz=G[:,:history_dim];Gu=G[:,history_dim:]
    F=-np.linalg.solve(np.eye(10)+Gu.T@Gu,Gu.T@Gz)
    gram=X.T@X;cross=X.T@Y;eigs=np.linalg.eigvalsh(gram)
    return dict(G=G,F=F,XtX=gram,XtY=cross,scales=scales,rank=int(rank),singular_values=sv,
        condition_scaled=float(sv[0]/sv[-1]),condition_raw=float(np.sqrt(eigs[-1]/eigs[0])),
        normal_residual=float(np.linalg.norm(gram@coef-cross)/max(1.,np.linalg.norm(cross))))

def population(protocol):
    rows=[];matrices=[]
    for ei,(e,ex) in enumerate(zip(protocol['structural_axis']['population_e'],protocol['structural_axis']['population_e_exact'])):
        for bi,(beta,bx) in enumerate(zip(protocol['structural_axis']['population_beta'],protocol['structural_axis']['population_beta_exact'])):
            index=ei*5+bi;A=np.array([[e,10.],[0.,2/3]]);B=np.array([[beta],[1.]])
            F1,F3,pred=predictors(A,B);lo,hi,bound=get_bounds(ex,beta)
            name=f'e{ei}_beta{bx}'
            identity=dict(case=name,population_index=index,e=float(e),e_exact=ex,beta=float(beta),beta_exact=bx,a=2/3,c=10.,H=10)
            row,mats=evaluate(A,B,F1,F3,identity,lo,hi)
            row['static_witness_gain']=bound['feasible_gain']
            row['static_witness_cost']=static_cost(A,B,bound['feasible_gain'])[0]
            rows.append(row);matrices.append(dict(identity,A=A,B=B,C=[[1.,0.]],W=np.eye(2),V=1.,regression=pred,controllers=mats))
    dump(ROOT/'population_results.json',rows);dump(ROOT/'population_matrices.json',matrices)
    write_csv(ROOT/'population_results.csv',rows)
    return rows

def run_plant(task):
    pi,plant,protocol=task;start=time.time();maxN=max(protocol['N_transitions']);H=10
    e=float(plant['e']);beta=float(plant['beta']);A=np.array([[e,10.],[0.,2/3]]);B=np.array([[beta],[1.]])
    Sigma=solve_discrete_lyapunov(A,np.eye(2)+B@B.T);chol=np.linalg.cholesky(Sigma)
    lo,hi,_=get_bounds(plant['e_exact'],plant['beta'])
    arrays={k:[] for k in ['plant_index','replicate_index','N','YtY']}
    keys=['G','F','XtX','XtY','scales','rank','singular_values','condition_scaled','condition_raw','normal_residual']
    for kind in ['current','memory']:arrays.update({key+'_'+kind:[] for key in keys})
    rows=[];manifest=[]
    for rep in range(protocol['independent_replicates_per_plant']):
        seed=[protocol['seeds']['base'],pi,rep]
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        x0=chol@rng.standard_normal(2);u=rng.standard_normal(maxN);w=rng.standard_normal((maxN,2));v=rng.standard_normal(maxN+1)
        x2=np.empty(maxN+1);x2[0]=x0[1]
        x2[1:]=lfilter([1.],[1.,-2/3],u+w[:,1],zi=[2/3*x0[1]])[0]
        x1=np.empty(maxN+1);x1[0]=x0[0]
        x1[1:]=lfilter([1.],[1.,-e],10*x2[:-1]+beta*u+w[:,0],zi=[e*x0[0]])[0]
        y=x1+v
        path=ROOT/'raw_data'/f"{plant['name']}_rep{rep:03d}.npz"
        np.savez_compressed(path,x0=x0,u=u,y=y)
        manifest.append(dict(plant=plant['name'],plant_index=pi,replicate_index=rep,seed_sequence=seed,
            path=str(path.relative_to(ROOT)),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),n_transitions=maxN,x0=x0.tolist()))
        for N in protocol['N_transitions']:
            t=np.arange(1,N-H+1)
            U=sliding_window_view(u[:N],H)[1:N-H+1]
            Y=np.ascontiguousarray(sliding_window_view(y[:N+1],H)[2:N-H+2])
            Xc=np.column_stack((y[t],U));Xm=np.column_stack((y[t],y[t-1],u[t-1],U))
            assert Xc.shape==(N-H,11) and Xm.shape==(N-H,13) and Y.shape==(N-H,10)
            assert Y[-1,-1]==y[N] and Xc[-1,-1]==u[N-1] and Xm[0,2]==u[0]
            current=fit_predictor(Xc,Y,1);memory=fit_predictor(Xm,Y,3)
            identity=dict(plant=plant['name'],plant_index=pi,replicate=rep,N=N,M=N-H,
                e=e,e_exact=plant['e_exact'],beta=beta,beta_exact=str(Fraction(str(beta))),a=2/3,c=10.,H=10,
                rank_current=current['rank'],rank_memory=memory['rank'])
            row,_=evaluate(A,B,current['F'],memory['F'],identity,lo,hi);rows.append(row)
            for key,value in [('plant_index',pi),('replicate_index',rep),('N',N),('YtY',Y.T@Y)]:arrays[key].append(value)
            for kind,fit in [('current',current),('memory',memory)]:
                for key in keys:arrays[key+'_'+kind].append(fit[key])
        if (rep+1)%50==0:
            msg=f"{plant['name']}: {rep+1}/200 trajectories, {(rep+1)*2} fit cases; elapsed {time.time()-start:.1f}s"
            with (ROOT/'run.log').open('a') as f:f.write(msg+'\n')
            print(msg,flush=True)
    np.savez_compressed(ROOT/f'fits_{pi}.npz',**{k:np.asarray(v) for k,v in arrays.items()})
    dump(ROOT/f'controller_results_{pi}.json',rows);dump(ROOT/f'seed_manifest_{pi}.json',manifest)
    return pi

def quantiles(values):
    if not len(values):return dict(n=0,q25=None,median=None,q75=None)
    q=np.quantile(values,[.25,.5,.75]);return dict(n=len(values),q25=float(q[0]),median=float(q[1]),q75=float(q[2]))

def summarize(rows,protocol,poprows):
    cells=[]
    for pi,plant in enumerate(protocol['learning_plants']):
        for N in protocol['N_transitions']:
            rr=[r for r in rows if r['plant_index']==pi and r['N']==N];n=len(rr);k=sum(r['primary_event'] for r in rr)
            tail=.05/8/2
            ci=[0. if k==0 else float(beta_distribution.ppf(tail,k,n-k+1)),1. if k==n else float(beta_distribution.ppf(1-tail,k+1,n-k))]
            gaps={}
            for f,t in [('original','chunk'),('chunk','half'),('chunk','memory')]:
                gaps[f+'_minus_'+t]=quantiles([r['J_'+f]-r['J_'+t] for r in rr if r['stable_'+f] and r['stable_'+t]])
            for part in ['lower','upper']:
                gaps['static_'+part+'_minus_chunk']=quantiles([r['J_static_'+part]-r['J_chunk'] for r in rr if r['stable_chunk']])
            cells.append(dict(plant=plant['name'],plant_index=pi,e=plant['e'],beta=plant['beta'],N=N,n=n,
                J_static_lower=rr[0]['J_static_lower'],J_static_upper=rr[0]['J_static_upper'],
                primary_successes=k,primary_probability=k/n,simultaneous_95_interval=ci,
                stable_counts={name:sum(r['stable_'+name] for r in rr) for name in CONTROLLERS},
                unresolved_counts={name:sum(r['unresolved_'+name] for r in rr) for name in CONTROLLERS},
                secondary_counts_descriptive={name:sum(r[name] for r in rr) for name in SECONDARY},
                stable_only_cost_quantiles_descriptive={name:quantiles([r['J_'+name] for r in rr if r['stable_'+name]]) for name in CONTROLLERS},
                both_stable_gap_quantiles_descriptive=gaps))
    return dict(step='17B.3',protocol_sha256=EXPECTED_SHA,n_population_cells=len(poprows),
        n_population_controller_outcomes=4*len(poprows),n_fit_cases=len(rows),n_predictors=2*len(rows),
        n_controller_outcomes=4*len(rows),n_independent_trajectories=800,cells=cells,
        all_ranks_full=all(r['rank_current']==11 and r['rank_memory']==13 for r in rows),
        unstable_controller_outcomes=sum(not r['stable_'+name] for r in rows for name in CONTROLLERS),
        max_lyapunov_residual=max(r['lyapunov_residual_'+name] for r in rows for name in CONTROLLERS if r['lyapunov_residual_'+name] is not None),
        probability_note='Eight simultaneous95% Clopper-Pearson intervals, Bonferroni alpha=.05/8, tail=.003125. All200 trials included. Training-distribution probabilities only.',
        cost_note='Stable-only and both-stable medians/IQR are conditional descriptive summaries, not unconditional expectations or confidence bands.')

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)

def main():
    started=time.time();p=ROOT/'protocol.json';assert hashlib.sha256(p.read_bytes()).hexdigest()==EXPECTED_SHA
    protocol=json.loads(p.read_text());(ROOT/'raw_data').mkdir(exist_ok=True)
    (ROOT/'run.log').write_text('Frozen Step17B.3 run started\n')
    poprows=population(protocol)
    tasks=[(i,p,protocol) for i,p in enumerate(protocol['learning_plants'])]
    with ProcessPoolExecutor(max_workers=4) as ex:list(ex.map(run_plant,tasks))
    rows=[];manifest=[];data=[]
    for i in range(4):
        rows+=json.loads((ROOT/f'controller_results_{i}.json').read_text())
        manifest+=json.loads((ROOT/f'seed_manifest_{i}.json').read_text())
        with np.load(ROOT/f'fits_{i}.npz') as z:data.append({k:z[k] for k in z.files})
    np.savez_compressed(ROOT/'fits.npz',**{k:np.concatenate([d[k] for d in data]) for k in data[0]})
    dump(ROOT/'controller_results.json',rows);write_csv(ROOT/'controller_results.csv',rows);dump(ROOT/'seed_manifest.json',manifest)
    summary=summarize(rows,protocol,poprows);dump(ROOT/'summary.json',summary)
    runtime=dict(python=sys.version,numpy=np.__version__,scipy=scipy.__version__,platform=platform.platform(),
        protocol_sha256=EXPECTED_SHA,code_sha256={n:hashlib.sha256((ROOT/n).read_bytes()).hexdigest() for n in ['structural_study.py','generalized_control.py']},
        n_raw_files=len(manifest),raw_total_bytes=sum((ROOT/r['path']).stat().st_size for r in manifest),
        run_complete=True,worker_processes=4,blas_threads=1,elapsed_seconds=time.time()-started)
    dump(ROOT/'runtime_metadata.json',runtime)
    for c in summary['cells']:print(c['plant'],c['N'],c['primary_successes'],c['simultaneous_95_interval'],c['stable_counts'],flush=True)
    with (ROOT/'run.log').open('a') as f:f.write('Completed10populationcells,1600fitcases,3200predictors,6400learnedcontrollers.\n')

if __name__=='__main__':main()
