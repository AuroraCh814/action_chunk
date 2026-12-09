"""Frozen Step 17B.2: full unrestricted learned multistep predictor experiment.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1.
Two endpoint workers use independent PCG64 seed streams. No gain is tuned on
the evaluation plant; the known plant is used exclusively for diagnostics.
"""
from pathlib import Path
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')
import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.linalg import lstsq, solve_discrete_lyapunov
from scipy.signal import lfilter
from scipy.stats import beta
from control_evaluation import static_cost, chunk_cost, memory_cost, case, jsonable

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA = '32583a6f62eb1dbefa4af7f40a6fb16ab5eb3c0fa7fd87c2fa101be00baaff77'
CONTROLLERS = ['original', 'chunk', 'half', 'memory']


def dump_json(path, value):
    # Infinity is retained explicitly for unstable controllers in the raw JSON.
    path.write_text(json.dumps(jsonable(value), indent=2, allow_nan=True)+'\n')


def fit_predictor(X, Y, history_dim):
    scales = np.sqrt(np.mean(X*X, axis=0))
    if np.any(scales == 0):
        raise RuntimeError('zero RMS regressor: frozen OLS fit is undefined')
    Xs = X/scales
    coef_scaled, _, rank, singular = lstsq(Xs, Y, cond=None,
                                          lapack_driver='gelsd', check_finite=False)
    coef = coef_scaled/scales[:,None]
    G = coef.T
    Gz, Gu = G[:,:history_dim], G[:,history_dim:]
    F = -np.linalg.solve(np.eye(Gu.shape[1])+Gu.T@Gu, Gu.T@Gz)
    gram, cross = X.T@X, X.T@Y
    raw_eigs = np.linalg.eigvalsh(gram)
    raw_condition = np.sqrt(raw_eigs[-1]/raw_eigs[0]) if raw_eigs[0]>0 else np.inf
    normal_residual = np.linalg.norm(gram@coef-cross)/max(1.,np.linalg.norm(cross))
    return dict(G=G, F=F, XtX=gram, XtY=cross, scales=scales,
                rank=int(rank), singular_values=singular,
                condition_scaled=float(singular[0]/singular[-1]),
                condition_raw=float(raw_condition), normal_residual=float(normal_residual))


def strictly_less(x,y):
    return bool(np.isfinite(x) and np.isfinite(y) and
                y-x > 1e-9*max(1.,abs(x),abs(y)))


def evaluate(A, Fc, Fm, floor, plant_name, replicate, N, ranks):
    out = {'plant':plant_name,'replicate':replicate,'N':N,'M':N-10,
           'rank_current':ranks[0], 'rank_memory':ranks[1],
           'static_lower_bound':floor}
    values = [static_cost(A,float(Fc[0,0])),
              chunk_cost(A,float(Fc[0,0]),float(Fc[1,0])),
              static_cost(A,float(Fc[0,0]/2)), memory_cost(A,Fm[0])]
    for name,(cost,rho,res,_) in zip(CONTROLLERS,values):
        out['J_'+name] = float(cost)
        out['rho_'+name] = float(rho)
        out['stable_'+name] = bool(rho<1.)
        out['unresolved_'+name] = bool(abs(rho-1.)<=1e-10)
        out['lyapunov_residual_'+name] = res
    valid = {k:out['stable_'+k] and not out['unresolved_'+k] for k in CONTROLLERS}
    jo,jc,jh,jm = [out['J_'+k] for k in CONTROLLERS]
    out['chunk_beats_original'] = bool(valid['chunk'] and valid['original'] and strictly_less(jc,jo))
    out['half_beats_chunk'] = bool(valid['half'] and valid['chunk'] and strictly_less(jh,jc))
    out['chunk_below_static_floor'] = bool(valid['chunk'] and strictly_less(jc,floor))
    out['memory_beats_chunk'] = bool(valid['memory'] and valid['chunk'] and strictly_less(jm,jc))
    if plant_name=='pure_delay':
        out['primary_event'] = bool(all(valid.values()) and strictly_less(jm,jh)
                    and strictly_less(jh,jc) and strictly_less(jc,jo))
    else:
        out['primary_event'] = bool(valid['original'] and valid['chunk'] and valid['memory']
                    and strictly_less(jm,jc) and strictly_less(jc,floor))
    return out


def run_plant(task):
    index,plant,protocol=task
    start=time.time()
    H=protocol['H']; budgets=protocol['N_transitions']; maxN=max(budgets)
    A=np.array([[plant['e'],plant['c']],[0.,plant['a']]])
    B=np.array([[0.],[1.]])
    Sigma=solve_discrete_lyapunov(A,np.eye(2)+B@B.T)
    chol=np.linalg.cholesky(Sigma)
    anchor,anchor_matrices=case(plant['a'],plant['e'],plant['c'],plant['name'],index)
    floor=anchor['static_lower_bound']
    rows,manifest=[],[]
    arrays={k:[] for k in ['plant_index','replicate_index','N','YtY']}
    fit_keys=['G','F','XtX','XtY','scales','rank','singular_values',
              'condition_scaled','condition_raw','normal_residual']
    for kind in ['current','memory']:
        arrays.update({k+'_'+kind:[] for k in fit_keys})
    for rep in range(protocol['independent_replicates_per_plant']):
        seed=[protocol['seeds']['base'],index,rep]
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence(seed)))
        x0=chol@rng.standard_normal(2)
        u=rng.standard_normal(maxN)
        w=rng.standard_normal((maxN,2))
        v=rng.standard_normal(maxN+1)
        x2=np.empty(maxN+1); x2[0]=x0[1]
        x2[1:]=lfilter([1.],[1.,-plant['a']],u+w[:,1],zi=[plant['a']*x0[1]])[0]
        x1=np.empty(maxN+1); x1[0]=x0[0]
        x1[1:]=lfilter([1.],[1.,-plant['e']],plant['c']*x2[:-1]+w[:,0],zi=[plant['e']*x0[0]])[0]
        y=x1+v
        rawpath=ROOT/'raw_data'/f"{plant['name']}_rep{rep:03d}.npz"
        np.savez_compressed(rawpath,x0=x0,u=u,y=y)
        manifest.append(dict(plant=plant['name'],plant_index=index,replicate_index=rep,
            seed_sequence=seed,path=str(rawpath.relative_to(ROOT)),
            sha256=hashlib.sha256(rawpath.read_bytes()).hexdigest(),
            n_transitions=maxN,x0=x0.tolist()))
        for N in budgets:
            # t=1,...,N-H. First target index is 2; final target index is N.
            t=np.arange(1,N-H+1)
            U=sliding_window_view(u[:N],H)[1:N-H+1]
            Y=np.ascontiguousarray(sliding_window_view(y[:N+1],H)[2:N-H+2])
            Xc=np.column_stack((y[t],U))
            Xm=np.column_stack((y[t],y[t-1],u[t-1],U))
            assert Xc.shape==(N-H,H+1) and Xm.shape==(N-H,H+3)
            assert Y.shape==(N-H,H) and Y[-1,-1]==y[N]
            assert Xc[-1,-1]==u[N-1] and Xm[0,2]==u[0]
            current=fit_predictor(Xc,Y,1); memory=fit_predictor(Xm,Y,3)
            rows.append(evaluate(A,current['F'],memory['F'],floor,plant['name'],rep,N,
                                 [current['rank'],memory['rank']]))
            arrays['plant_index'].append(index);arrays['replicate_index'].append(rep)
            arrays['N'].append(N);arrays['YtY'].append(Y.T@Y)
            for kind,fit in [('current',current),('memory',memory)]:
                for key in fit_keys:arrays[key+'_'+kind].append(fit[key])
        if (rep+1)%50==0:
            message=f"{plant['name']}: {rep+1}/200 trajectories, {(rep+1)*4} fit cases; elapsed {time.time()-start:.1f}s"
            with (ROOT/'run.log').open('a') as file:file.write(message+'\n')
            print(message,flush=True)
    arrays={k:np.asarray(v) for k,v in arrays.items()}
    np.savez_compressed(ROOT/f'fits_{index}.npz',**arrays)
    dump_json(ROOT/f'controller_results_{index}.json',rows)
    dump_json(ROOT/f'seed_manifest_{index}.json',manifest)
    dump_json(ROOT/f'population_anchor_{index}.json',dict(summary=anchor,matrices=anchor_matrices))
    return index


def quantiles(values):
    arr=np.asarray(values,dtype=float)
    if len(arr)==0:return dict(n=0,q25=None,median=None,q75=None)
    q=np.quantile(arr,[.25,.5,.75])
    return dict(n=len(arr),q25=float(q[0]),median=float(q[1]),q75=float(q[2]))


def summarize(rows,protocol):
    cells=[]
    for plant in protocol['plants']:
        for N in protocol['N_transitions']:
            rr=[r for r in rows if r['plant']==plant['name'] and r['N']==N]
            n=len(rr);k=sum(r['primary_event'] for r in rr);tail=.05/8/2
            low=0. if k==0 else float(beta.ppf(tail,k,n-k+1))
            high=1. if k==n else float(beta.ppf(1-tail,k+1,n-k))
            stable={name:sum(r['stable_'+name] for r in rr) for name in CONTROLLERS}
            unresolved={name:sum(r['unresolved_'+name] for r in rr) for name in CONTROLLERS}
            secondary={name:sum(r[name] for r in rr) for name in
                ['chunk_beats_original','half_beats_chunk','chunk_below_static_floor','memory_beats_chunk']}
            costsummary={name:quantiles([r['J_'+name] for r in rr if r['stable_'+name]])
                         for name in CONTROLLERS}
            gaps={}
            for first,second in [('original','chunk'),('chunk','half'),('chunk','memory')]:
                gaps[first+'_minus_'+second]=quantiles([r['J_'+first]-r['J_'+second] for r in rr
                    if r['stable_'+first] and r['stable_'+second]])
            gaps['static_floor_minus_chunk']=quantiles([r['static_lower_bound']-r['J_chunk']
                    for r in rr if r['stable_chunk']])
            cells.append(dict(plant=plant['name'],N=N,n=n,primary_successes=k,
                primary_probability=k/n,simultaneous_95_interval=[low,high],
                stable_counts=stable,unresolved_counts=unresolved,secondary_counts_descriptive=secondary,
                stable_only_cost_quantiles_descriptive=costsummary,
                both_stable_gap_quantiles_descriptive=gaps))
    return dict(step='17B.2',protocol_sha256=EXPECTED_SHA,n_fit_cases=len(rows),
                n_predictors=2*len(rows),n_controller_outcomes=4*len(rows),
                n_independent_trajectories=400,cells=cells,
                probability_note='Eight simultaneous 95% Clopper-Pearson intervals; Bonferroni alpha=.05/8, tail=.003125; denominator200 includes all fits.',
                cost_note='Cost and gap quantiles are conditional descriptive summaries of stable fits (both stable for paired differences), not unconditional means.',
                max_lyapunov_residual=max(r['lyapunov_residual_'+name] for r in rows for name in CONTROLLERS
                                         if r['lyapunov_residual_'+name] is not None),
                all_ranks_full=all(r['rank_current']==11 and r['rank_memory']==13 for r in rows))


def main():
    protocolpath=ROOT/'protocol.json'
    assert hashlib.sha256(protocolpath.read_bytes()).hexdigest()==EXPECTED_SHA
    protocol=json.loads(protocolpath.read_text())
    (ROOT/'raw_data').mkdir(exist_ok=True)
    (ROOT/'run.log').write_text('Frozen Step17B.2 run started\n')
    tasks=[(i,p,protocol) for i,p in enumerate(protocol['plants'])]
    with ProcessPoolExecutor(max_workers=2) as executor:
        list(executor.map(run_plant,tasks))
    rows=[];manifest=[];anchors=[];data=[]
    for i in range(2):
        rows+=json.loads((ROOT/f'controller_results_{i}.json').read_text())
        manifest+=json.loads((ROOT/f'seed_manifest_{i}.json').read_text())
        anchors.append(json.loads((ROOT/f'population_anchor_{i}.json').read_text()))
        with np.load(ROOT/f'fits_{i}.npz') as z:data.append({k:z[k] for k in z.files})
    np.savez_compressed(ROOT/'fits.npz',**{k:np.concatenate([d[k] for d in data],axis=0) for k in data[0]})
    dump_json(ROOT/'controller_results.json',rows)
    with (ROOT/'controller_results.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    dump_json(ROOT/'seed_manifest.json',manifest)
    dump_json(ROOT/'population_anchors.json',anchors)
    summary=summarize(rows,protocol)
    dump_json(ROOT/'summary.json',summary)
    for cell in summary['cells']:
        print(cell['plant'],cell['N'],cell['primary_successes'],cell['simultaneous_95_interval'],cell['stable_counts'],flush=True)
    (ROOT/'run.log').open('a').write('Completed all 1600 fit cases, 3200 predictors, 6400 controllers.\n')


if __name__=='__main__':main()
