"""Independent numerical audit of the frozen Step 17B.2 experiment.

This file does not import the primary learning or evaluation implementations.
Chunk costs use a three-state periodic realization retaining the old measured
output. Covariances use a Kronecker linear solve, planners use an augmented
least-squares problem, and selected raw regressions use unscaled GELSS SVD.
Run: OPENBLAS_NUM_THREADS=1 python audit_learning.py
"""
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq
from scipy.stats import binom

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA = '32583a6f62eb1dbefa4af7f40a6fb16ab5eb3c0fa7fd87c2fa101be00baaff77'
NAMES = ('original', 'chunk', 'half', 'memory')
METRICS = {}
CHECKS = {}


def checked(name, ok):
    CHECKS[name] = CHECKS.get(name, 0) + 1
    if not bool(ok):
        raise AssertionError(name)


def error(name, actual, expected, tolerance=1e-9):
    a, b = np.asarray(actual), np.asarray(expected)
    rel = float(np.linalg.norm(a-b) / max(1., float(np.linalg.norm(b))))
    METRICS[name] = max(METRICS.get(name, 0.), rel)
    checked(name, np.isfinite(rel) and rel < tolerance)


def covariance(M, Q):
    rho = float(max(abs(np.linalg.eigvals(M))))
    if rho >= 1:
        return None, rho
    d = len(M)
    S = np.linalg.solve(np.eye(d*d)-np.kron(M, M), Q.reshape(-1, order='F')).reshape((d,d), order='F')
    error('covariance_symmetry', S, S.T, 1e-9)
    S = (S+S.T)/2
    error('covariance_equation_residual', S, M@S@M.T+Q, 1e-9)
    checked('covariance_positive_semidefinite', np.linalg.eigvalsh(S)[0] > -1e-9*max(1., np.linalg.norm(S)))
    return S, rho


def feedback_cost(A, gain):
    """Generic controller state realization of static or one-step memory law."""
    gain = np.asarray(gain).reshape(-1)
    nm = 0 if len(gain) == 1 else 2
    n = 2+nm
    B = np.array([0., 1.])
    ymap = np.zeros(n); ymap[0] = 1.
    umap = gain[0]*ymap
    if nm:
        umap[2:] = gain[1:]
    M = np.zeros((n,n)); M[:2,:2] = A
    M[:2] += np.outer(B, umap)
    G = np.zeros((n,3)); G[:2,:2] = np.eye(2)
    G[:2,2] = B*gain[0]
    if nm:
        M[2] = ymap; M[3] = umap
        G[2,2] = 1.; G[3,2] = gain[0]
    S, rho = covariance(M, G@G.T)
    if S is None:
        return float('inf'), rho
    outputs = np.stack((ymap, umap))
    direct = np.array([1., gain[0]])
    return float(np.trace(outputs@S@outputs.T)+direct@direct), rho


def periodic_chunk_cost(A, gains):
    """q=(x,held_y); refresh held_y only at the first phase of each chunk."""
    f0, f1 = np.asarray(gains).reshape(-1)[:2]
    B = np.array([0., 1.]); C = np.array([1., 0.])
    M0 = np.zeros((3,3)); M0[:2,:2] = A+f0*np.outer(B,C)
    M0[2,:2] = C
    G0 = np.zeros((3,3)); G0[:2,:2] = np.eye(2)
    G0[:,2] = np.r_[f0*B, 1.]
    Q0 = G0@G0.T
    M1 = np.zeros((3,3)); M1[:2,:2] = A; M1[:2,2] = f1*B
    Q1 = np.diag([1., 1., 0.])
    S0, rho = covariance(M1@M0, M1@Q0@M1.T+Q1)
    if S0 is None:
        return float('inf'), rho
    S1 = M0@S0@M0.T+Q0
    error('periodic_covariance_closure', S0, M1@S1@M1.T+Q1, 1e-9)
    phase0 = (1+f0*f0)*(S0[0,0]+1)
    phase1 = S1[0,0]+1+f1*f1*S1[2,2]
    return float((phase0+phase1)/2), rho


def planner(G, d):
    Gz, Gu = G[:,:d], G[:,d:]
    return np.linalg.lstsq(np.vstack((Gu, np.eye(10))),
        np.vstack((-Gz, np.zeros((10,d)))), rcond=None)[0]


def below(a, b):
    return bool(np.isfinite(a) and np.isfinite(b) and b-a > 1e-9*max(1.,abs(a),abs(b)))


def static_floor(a, e, c):
    # Positive real root of D(1+D)^2 = (a+e)^2; independent polynomial solve.
    roots = np.roots([1.,2.,1.,-(a+e)**2])
    D = next(float(r.real) for r in roots if abs(r.imag)<1e-12 and 0<=r.real<1)
    return c*c/((1-D)**2*(1+D))


def cp_interval(k, n):
    # Invert binomial tails directly, independently of primary beta quantiles.
    tail = .05/8/2
    low = 0. if k == 0 else brentq(lambda p: binom.sf(k-1,n,p)-tail, 0.,1.,xtol=1e-14)
    high = 1. if k == n else brentq(lambda p: binom.cdf(k,n,p)-tail, 0.,1.,xtol=1e-14)
    return [low,high]


def main():
    protocol = json.loads((ROOT/'protocol.json').read_text())
    checked('frozen_protocol_sha256', hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==EXPECTED_SHA)
    rows = json.loads((ROOT/'controller_results.json').read_text())
    summary = json.loads((ROOT/'summary.json').read_text())
    manifest = json.loads((ROOT/'seed_manifest.json').read_text())
    anchors = json.loads((ROOT/'population_anchors.json').read_text())
    with np.load(ROOT/'fits.npz') as archive:
        fits = {k:archive[k] for k in archive.files}
    checked('all_1600_fit_cases_retained', len(rows)==1600)
    checked('all_400_raw_datasets_retained', len(manifest)==400 and len(list((ROOT/'raw_data').glob('*.npz')))==400)
    checked('unique_training_seed_sequences', len({tuple(m['seed_sequence']) for m in manifest})==400)
    checked('unique_raw_dataset_hashes', len({m['sha256'] for m in manifest})==400)
    primary = {}; stats = {}; independent = []
    for i, row in enumerate(rows):
        pi, rep, N = int(fits['plant_index'][i]), int(fits['replicate_index'][i]), int(fits['N'][i])
        p = protocol['plants'][pi]; name=p['name']
        checked('fit_to_result_identity', row['plant']==name and row['replicate']==rep and row['N']==N and row['M']==N-10)
        A = np.array([[p['e'],p['c']],[0.,p['a']]])
        floor = static_floor(p['a'],p['e'],p['c'])
        error('analytic_static_floor', floor,row['static_lower_bound'],1e-12)
        gains = {}
        for kind, d in [('current',1),('memory',3)]:
            G, F = fits['G_'+kind][i], fits['F_'+kind][i]
            error('all_3200_planner_maps', planner(G,d), F,1e-10)
            error('all_3200_OLS_normal_equations', fits['XtX_'+kind][i]@G.T, fits['XtY_'+kind][i],1e-9)
            checked('all_3200_full_rank', int(fits['rank_'+kind][i])==10+d)
            error('stored_RMS_scales', np.sqrt(np.diag(fits['XtX_'+kind][i])/(N-10)),fits['scales_'+kind][i],1e-10)
            gains[kind] = F
        f, fm = gains['current'][:,0], gains['memory'][0]
        evaluations = [feedback_cost(A,[f[0]]),periodic_chunk_cost(A,f),feedback_cost(A,[f[0]/2]),feedback_cost(A,fm)]
        costs, valid = {}, {}
        for controller,(j,rho) in zip(NAMES,evaluations):
            checked('all_6400_stability_classifications', (rho<1)==row['stable_'+controller])
            error('all_6400_spectral_radii', rho,row['rho_'+controller],1e-9)
            if np.isfinite(j):
                error('all_finite_stationary_costs',j,row['J_'+controller],1e-9)
                if controller in ('original','half'):
                    checked('all_stable_static_costs_above_floor', j >= floor-1e-8*floor)
            else:
                checked('all_unstable_costs_retained_as_infinity', np.isposinf(row['J_'+controller]))
            unresolved = abs(rho-1)<=1e-10
            checked('numerical_stability_ambiguity_flags', unresolved==row['unresolved_'+controller])
            valid[controller] = rho<1 and not unresolved; costs[controller] = j
        jo,jc,jh,jm = (costs[n] for n in NAMES)
        event = (all(valid.values()) and below(jm,jh) and below(jh,jc) and below(jc,jo)) if pi==0 else (
            valid['original'] and valid['chunk'] and valid['memory'] and below(jm,jc) and below(jc,floor))
        checked('all_1600_primary_event_flags', bool(event)==row['primary_event'])
        secondary = dict(chunk_beats_original=valid['chunk'] and valid['original'] and below(jc,jo),
            half_beats_chunk=valid['half'] and valid['chunk'] and below(jh,jc),
            chunk_below_static_floor=valid['chunk'] and below(jc,floor),
            memory_beats_chunk=valid['memory'] and valid['chunk'] and below(jm,jc))
        for k,v in secondary.items(): checked('all_6400_secondary_event_flags',bool(v)==row[k])
        independent.append(dict(plant=name,N=N,replicate=rep,primary_event=bool(event),costs=costs,
                                stable={n: ev[1]<1 for n,ev in zip(NAMES,evaluations)},secondary=secondary))
    for cell in summary['cells']:
        rr = [r for r in independent if r['plant']==cell['plant'] and r['N']==cell['N']]
        k=sum(r['primary_event'] for r in rr); n=len(rr)
        checked('eight_primary_counts', n==200 and k==cell['primary_successes'])
        error('eight_simultaneous_confidence_intervals',cp_interval(k,n),cell['simultaneous_95_interval'],1e-11)
        for c in NAMES:
            checked('stable_count_summaries',sum(r['stable'][c] for r in rr)==cell['stable_counts'][c])
            vals=[r['costs'][c] for r in rr if r['stable'][c]]
            q=cell['stable_only_cost_quantiles_descriptive'][c]
            checked('stable_only_quantile_denominators',len(vals)==q['n'])
            error('stable_only_quantile_summaries',np.quantile(vals,[.25,.5,.75]),[q['q25'],q['median'],q['q75']],1e-9)
        for s,count in cell['secondary_counts_descriptive'].items():
            checked('secondary_count_summaries',sum(r['secondary'][s] for r in rr)==count)
        primary[cell['plant']+':'+str(cell['N'])]=dict(successes=k,denominator=n,simultaneous95=cp_interval(k,n))
    # Dataset checks cover every saved hash and every seed identity. Selected
    # datasets receive independent full direct recurrence and unscaled refits.
    sample_reps = (0,99,199)
    raw_sizes = 0
    for record in manifest:
        path = ROOT/record['path']; raw_sizes += path.stat().st_size
        checked('all_400_raw_file_hashes',hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'])
        pi,rep = record['plant_index'],record['replicate_index']; p=protocol['plants'][pi]
        checked('all_400_seed_definitions', record['seed_sequence']==[2026110402,pi,rep])
        if rep not in sample_reps: continue
        with np.load(path) as data: x0,u,y = data['x0'],data['u'],data['y']
        checked('sample_raw_float64_shapes',x0.shape==(2,) and u.shape==(65536,) and y.shape==(65537,) and all(x.dtype==np.float64 for x in (x0,u,y)))
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026110402,pi,rep])))
        A=np.array([[p['e'],p['c']],[0.,p['a']]])
        Sigma,_=covariance(A,np.diag([1.,2.]))
        xinit=np.linalg.cholesky(Sigma)@rng.standard_normal(2)
        uu=rng.standard_normal(65536); w=rng.standard_normal((65536,2)); v=rng.standard_normal(65537)
        error('sample_stationary_initial_state',xinit,x0,1e-12)
        checked('sample_exact_input_stream',np.array_equal(u,uu))
        xx=np.empty((65537,2));xx[0]=xinit
        for t in range(65536):
            xx[t+1]=A@xx[t]+np.array([0.,uu[t]])+w[t]
        error('sample_full_direct_simulation',xx[:,0]+v,y,1e-12)
        for N in protocol['N_transitions']:
            t=np.arange(1,N-10+1)
            # Explicit offsets instead of primary sliding_window_view.
            target=np.stack([y[t+j] for j in range(1,11)],axis=1)
            future=np.stack([u[t+j] for j in range(10)],axis=1)
            current=np.column_stack((y[t],future))
            memory=np.column_stack((y[t],y[t-1],u[t-1],future))
            inds=np.where((fits['plant_index']==pi)&(fits['replicate_index']==rep)&(fits['N']==N))[0]
            checked('sample_unique_fit_key',len(inds)==1);i=int(inds[0])
            error('sample_target_moments',target.T@target,fits['YtY'][i],1e-10)
            checked('sample_window_first_and_last',target[0,0]==y[2] and target[-1,-1]==y[N] and future[-1,-1]==u[N-1] and memory[0,2]==u[0])
            for kind,X in [('current',current),('memory',memory)]:
                G,_,rank,_=lstsq(X,target,lapack_driver='gelss',cond=None)
                checked('sample_independent_full_rank',rank==X.shape[1])
                error('sample_48_independent_OLS_refits',G.T,fits['G_'+kind][i],1e-9)
                error('sample_48_Gram_matrices',X.T@X,fits['XtX_'+kind][i],1e-10)
                error('sample_48_cross_moments',X.T@target,fits['XtY_'+kind][i],1e-10)
    # Reproduce both earlier population endpoints and their independent costs.
    reference_path=ROOT.parent/'population'/'population_results.json'
    reference_sha256=hashlib.sha256(reference_path.read_bytes()).hexdigest()
    previous=json.loads(reference_path.read_text())
    for anchor,p in zip(anchors,protocol['plants']):
        a=anchor['summary']; m=anchor['matrices'];reg=m['regression']
        old=next(r for r in previous if r['a']==p['a'] and r['e']==p['e'] and r['c']==p['c'])
        A=np.asarray(m['A']); f=np.asarray(reg['F_current'])[:,0];fm=np.asarray(reg['F_memory'])[0]
        vals=[feedback_cost(A,[f[0]])[0],periodic_chunk_cost(A,f)[0],feedback_cost(A,[f[0]/2])[0],feedback_cost(A,fm)[0]]
        for name,j in zip(NAMES,vals):
            error('population_independent_costs',j,a['J_'+name],1e-10)
            error('population_previous_step_reproduction',j,old['J_'+name],1e-10)
        for kind,d in [('current',1),('memory',3)]:
            G=np.hstack((np.asarray(reg['Gz_'+kind]),np.asarray(reg['Gu'])))
            error('population_planner_maps',planner(G,d),reg['F_'+kind],1e-10)
    result=dict(step='17B.2',status='PASS',protocol_sha256=EXPECTED_SHA,
        checks=CHECKS,max_relative_errors=METRICS,primary_events=primary,
        audited_controller_outcomes=6400,audited_planner_maps=3200,
        independently_refit_predictors=48,independently_reconstructed_full_trajectories=6,
        raw_hashes_verified=400,raw_archive_bytes=raw_sizes,
        previous_population_reference=dict(path=reference_path.name,
            source='Population grid results from experiments/population',
            sha256=reference_sha256),
        independent_methods=['Periodic held-output augmented chunk realization',
            'Kronecker stationary covariance solve', 'Augmented planner least squares',
            'Unscaled GELSS SVD raw predictor refits', 'Direct full plant recurrence',
            'Binomial tail inversion for simultaneous intervals'],
        limitations=['Numerical audit, not formal proof of every implementation detail',
            'Full raw trajectory reconstruction and regression refits use fixed audit samples at replicates 0,99,199 in each plant',
            'All 6400 controller costs, all 3200 planner maps, all primary and secondary event flags, and all raw hashes audited'])
    (ROOT/'audit_learning.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__': main()
