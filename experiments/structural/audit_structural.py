"""Independent numerical audit of the frozen Step 17B.3 experiment.

This file does not import the primary learning or evaluation implementations.
Chunk costs use a three-state periodic realization retaining the old measured
output. Covariances use a Kronecker linear solve, planners use an augmented
least-squares problem, and selected raw regressions use unscaled GELSS SVD.
Run: OPENBLAS_NUM_THREADS=1 python audit_structural.py
"""
from pathlib import Path
from data_paths import result_path
import hashlib
import json
import numpy as np
from scipy.linalg import lstsq
from scipy.optimize import brentq
from scipy.stats import binom
from fractions import Fraction
from audit_static import audit_certificates

ROOT = Path(__file__).resolve().parent
EXPECTED_SHA = '280c59d9c89a372e1c86861bdccc8fdd7381ba60d3bc36274baf6d039734b88e'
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


def feedback_cost(A, B, gain):
    """Generic controller state realization of static or one-step memory law."""
    gain = np.asarray(gain).reshape(-1)
    nm = 0 if len(gain) == 1 else 2
    n = 2+nm
    B = np.asarray(B).reshape(2)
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


def periodic_chunk_cost(A, B, gains):
    """q=(x,held_y); refresh held_y only at the first phase of each chunk."""
    f0, f1 = np.asarray(gains).reshape(-1)[:2]
    B = np.asarray(B).reshape(2); C = np.array([1., 0.])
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


def cp_interval(k, n):
    # Invert binomial tails directly, independently of primary beta quantiles.
    tail = .05/8/2
    low = 0. if k == 0 else brentq(lambda p: binom.sf(k-1,n,p)-tail, 0.,1.,xtol=1e-14)
    high = 1. if k == n else brentq(lambda p: binom.cdf(k,n,p)-tail, 0.,1.,xtol=1e-14)
    return [low,high]


def dense_population(A,B,H=10):
    """Regress through independent primitive innovations x_-1,u,w,v."""
    B=np.asarray(B).reshape(2)
    S,_=covariance(A,np.eye(2)+np.outer(B,B))
    nu=H+1; nw=2*(H+1); nv=H+2
    dim=2+nu+nw+nv
    Cov=np.eye(dim);Cov[:2,:2]=S
    us=[];ws=[];vs=[]
    for j in range(H+1):
        u=np.zeros(dim);u[2+j]=1;us.append(u)
        w=np.zeros((2,dim));w[:,2+nu+2*j:2+nu+2*j+2]=np.eye(2);ws.append(w)
    for j in range(H+2):
        v=np.zeros(dim);v[2+nu+nw+j]=1;vs.append(v)
    state=np.zeros((2,dim));state[:,:2]=np.eye(2)
    ys=[state[0]+vs[0]]
    for j in range(H+1):
        state=A@state+np.outer(B,us[j])+ws[j]
        ys.append(state[0]+vs[j+1])
    target=np.stack(ys[2:])
    current=np.stack([ys[1],*us[1:]])
    history=np.stack([ys[1],ys[0],us[0]])
    memory=np.vstack((history,np.stack(us[1:])))
    output={}
    for name,X in [('current',current),('memory',memory)]:
        Rxx=X@Cov@X.T;Ryx=target@Cov@X.T
        output[name]=np.linalg.solve(Rxx,Ryx.T).T
    output['history_covariance']=history@Cov@history.T
    return output


def count_check(name, actual, expected):
    checked(name,int(actual)==int(expected))


def audit_row(row,A,B,Fc,Fm,bounds,prefix):
    lo,hi=bounds
    error(prefix+'_static_lower',row['J_static_lower'],lo,1e-13)
    error(prefix+'_static_upper',row['J_static_upper'],hi,1e-13)
    f=np.asarray(Fc).reshape(10);fm=np.asarray(Fm).reshape(10,3)[0]
    ev=[feedback_cost(A,B,[f[0]]),periodic_chunk_cost(A,B,f),
        feedback_cost(A,B,[f[0]/2]),feedback_cost(A,B,fm)]
    costs={};stable={};valid={}
    for name,(J,rho) in zip(NAMES,ev):
        checked(prefix+'_stability_classifications',(rho<1)==row['stable_'+name])
        error(prefix+'_spectral_radii',rho,row['rho_'+name],1e-9)
        stable[name]=rho<1
        if np.isfinite(J):
            error(prefix+'_finite_costs',J,row['J_'+name],1e-9)
            if name in ('original','half'):
                checked(prefix+'_static_cost_above_bound',J>=lo-1e-8*max(1.,lo))
        else:checked(prefix+'_unstable_costs_retained',np.isposinf(row['J_'+name]))
        ambiguous=abs(rho-1)<=1e-10
        checked(prefix+'_ambiguity_flags',ambiguous==row['unresolved_'+name])
        costs[name]=J;valid[name]=stable[name] and not ambiguous
    jo,jc,jh,jm=(costs[name] for name in NAMES)
    event=(all(valid.values()) and below(jm,jh) and below(jh,jc) and below(jc,jo)) if row['e']==0 else (
        valid['original'] and valid['chunk'] and valid['memory'] and below(jm,jc) and below(jc,lo))
    checked(prefix+'_primary_flags',bool(event)==row['primary_event'])
    secondary={'chunk_beats_original':valid['original'] and valid['chunk'] and below(jc,jo),
        'half_beats_chunk':valid['half'] and valid['chunk'] and below(jh,jc),
        'memory_beats_chunk':valid['memory'] and valid['chunk'] and below(jm,jc),
        'chunk_below_static_lower':valid['chunk'] and below(jc,lo),
        'chunk_above_static_upper':valid['chunk'] and below(hi,jc)}
    secondary['Gamma_unresolved']=valid['chunk'] and not secondary['chunk_below_static_lower'] and not secondary['chunk_above_static_upper']
    secondary['advantage_resistant']=secondary['chunk_beats_original'] and secondary['chunk_below_static_lower']
    secondary['advantage_removable']=secondary['chunk_beats_original'] and secondary['chunk_above_static_upper']
    for name,val in secondary.items():checked(prefix+'_secondary_flags',bool(val)==row[name])
    if np.isfinite(jc):
        error(prefix+'_Gamma_bracket',[lo-jc,hi-jc],[row['Gamma_lower'],row['Gamma_upper']],1e-9)
    else:checked(prefix+'_unstable_Gamma_undefined',row['Gamma_lower'] is None and row['Gamma_upper'] is None)
    if np.isfinite(jo) and np.isfinite(jc):error(prefix+'_Delta',jo-jc,row['Delta'],1e-9)
    else:checked(prefix+'_unstable_Delta_undefined',row['Delta'] is None)
    return dict(costs=costs,stable=stable,valid=valid,primary_event=bool(event),secondary=secondary)


def main():
    protocol=json.loads((ROOT/'protocol.json').read_text())
    checked('frozen_protocol_hash',hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest()==EXPECTED_SHA)
    static_audit=audit_certificates(result_path('static_results.json'))
    (ROOT/'audit_static.json').write_text(json.dumps(static_audit,indent=2)+'\n')
    certs=json.loads((result_path('static_results.json')).read_text())['cases']
    bounds={(c['e_exact'],c['beta_exact']):(c['J_static_lower'],c['J_static_upper']) for c in certs}
    rows=json.loads((ROOT/'controller_results.json').read_text())
    summary=json.loads((ROOT/'summary.json').read_text())
    manifest=json.loads((ROOT/'seed_manifest.json').read_text())
    pop=json.loads((ROOT/'population_results.json').read_text())
    pm=json.loads((ROOT/'population_matrices.json').read_text())
    with np.load(ROOT/'fits.npz') as z:fits={k:z[k] for k in z.files}
    checked('all1600fitcases_retained',len(rows)==1600)
    checked('all800rawdatasets_retained',len(manifest)==800 and len(list((ROOT/'raw_data').glob('*.npz')))==800)
    checked('unique800seeds',len({tuple(r['seed_sequence']) for r in manifest})==800)
    checked('unique800rawhashes',len({r['sha256'] for r in manifest})==800)
    independent=[]
    for i,row in enumerate(rows):
        pi,rep,N=(int(fits[k][i]) for k in ['plant_index','replicate_index','N'])
        plant=protocol['learning_plants'][pi]
        checked('fit_result_identity',row['plant']==plant['name'] and row['plant_index']==pi and row['replicate']==rep and row['N']==N and row['M']==N-10)
        A=np.array([[plant['e'],10.],[0.,2/3]]);B=np.array([plant['beta'],1.])
        for kind,d in [('current',1),('memory',3)]:
            G,F=fits['G_'+kind][i],fits['F_'+kind][i]
            error('all3200planner_maps',planner(G,d),F,1e-10)
            error('all3200OLS_normal_equations',fits['XtX_'+kind][i]@G.T,fits['XtY_'+kind][i],1e-9)
            checked('all3200fullrank',int(fits['rank_'+kind][i])==d+10)
            error('all3200RMSscales',np.sqrt(np.diag(fits['XtX_'+kind][i])/(N-10)),fits['scales_'+kind][i],1e-10)
        ev=audit_row(row,A,B,fits['F_current'][i],fits['F_memory'][i],bounds[(plant['e_exact'],str(Fraction(plant['beta'])))],'learned')
        ev.update(plant=plant['name'],plant_index=pi,N=N,replicate=rep,bounds=bounds[(plant['e_exact'],str(Fraction(plant['beta'])))])
        independent.append(ev)
    primary={}
    for cell in summary['cells']:
        rr=[r for r in independent if r['plant']==cell['plant'] and r['N']==cell['N']]
        n=len(rr);k=sum(r['primary_event'] for r in rr)
        checked('eight_primary_counts',n==200 and k==cell['primary_successes'])
        error('eight_simultaneous_intervals',cp_interval(k,n),cell['simultaneous_95_interval'],1e-11)
        for name in NAMES:
            checked('stable_count_summaries',sum(r['stable'][name] for r in rr)==cell['stable_counts'][name])
            vals=[r['costs'][name] for r in rr if r['stable'][name]]
            q=cell['stable_only_cost_quantiles_descriptive'][name]
            checked('conditional_quantile_denominators',len(vals)==q['n'])
            if vals:error('conditional_cost_quantiles',np.quantile(vals,[.25,.5,.75]),[q['q25'],q['median'],q['q75']],1e-9)
            else:checked('empty_conditional_quantiles',all(q[key] is None for key in ['q25','median','q75']))
        for name,count in cell['secondary_counts_descriptive'].items():
            checked('secondary_count_summaries',sum(r['secondary'][name] for r in rr)==count)
        for name,q in cell['both_stable_gap_quantiles_descriptive'].items():
            if name.startswith('static_'):
                bi=0 if 'lower' in name else 1
                vals=[r['bounds'][bi]-r['costs']['chunk'] for r in rr if r['stable']['chunk']]
            else:
                first,second=name.split('_minus_')
                vals=[r['costs'][first]-r['costs'][second] for r in rr if r['stable'][first] and r['stable'][second]]
            checked('paired_gap_denominators',len(vals)==q['n'])
            if vals:error('paired_gap_quantiles',np.quantile(vals,[.25,.5,.75]),[q['q25'],q['median'],q['q75']],1e-9)
        primary[cell['plant']+':'+str(cell['N'])]={'successes':k,'denominator':n,'simultaneous95':cp_interval(k,n)}
    rawbytes=0
    for record in manifest:
        path=ROOT/record['path'];rawbytes+=path.stat().st_size
        checked('all800raw_hashes',hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256'])
        pi,rep=record['plant_index'],record['replicate_index'];plant=protocol['learning_plants'][pi]
        checked('all800seed_definitions',record['seed_sequence']==[2026110403,pi,rep])
        if rep not in (0,99,199):continue
        with np.load(path) as z:x0,u,y=z['x0'],z['u'],z['y']
        checked('sample_raw_float64_shapes',x0.shape==(2,) and u.shape==(65536,) and y.shape==(65537,) and all(a.dtype==np.float64 for a in (x0,u,y)))
        rng=np.random.Generator(np.random.PCG64(np.random.SeedSequence([2026110403,pi,rep])))
        A=np.array([[plant['e'],10.],[0.,2/3]]);B=np.array([plant['beta'],1.])
        S,_=covariance(A,np.eye(2)+np.outer(B,B));xinit=np.linalg.cholesky(S)@rng.standard_normal(2)
        uu=rng.standard_normal(65536);w=rng.standard_normal((65536,2));v=rng.standard_normal(65537)
        error('sample_initial_stationary_states',xinit,x0,1e-12)
        checked('sample_exact_input_streams',np.array_equal(u,uu))
        xx=np.empty((65537,2));xx[0]=xinit
        for t in range(65536):xx[t+1]=A@xx[t]+B*uu[t]+w[t]
        error('sample_full_direct_simulations',xx[:,0]+v,y,1e-12)
        for N in protocol['N_transitions']:
            t=np.arange(1,N-10+1)
            target=np.stack([y[t+j] for j in range(1,11)],axis=1)
            future=np.stack([u[t+j] for j in range(10)],axis=1)
            Xs={'current':np.column_stack((y[t],future)), 'memory':np.column_stack((y[t],y[t-1],u[t-1],future))}
            indices=np.where((fits['plant_index']==pi)&(fits['replicate_index']==rep)&(fits['N']==N))[0]
            checked('sample_fit_key_unique',len(indices)==1);i=int(indices[0])
            error('sample_target_moments',target.T@target,fits['YtY'][i],1e-10)
            checked('sample_index_endpoints',target[0,0]==y[2] and target[-1,-1]==y[N] and future[-1,-1]==u[N-1] and Xs['memory'][0,2]==u[0])
            for kind,X in Xs.items():
                coef,_,rank,_=lstsq(X,target,lapack_driver='gelss',cond=None)
                checked('sample_independent_rank',rank==X.shape[1])
                error('sample48independentOLSrefits',coef.T,fits['G_'+kind][i],1e-9)
                error('sample48Gram_matrices',X.T@X,fits['XtX_'+kind][i],1e-10)
                error('sample48cross_moments',X.T@target,fits['XtY_'+kind][i],1e-10)
    checked('population10cases',len(pop)==len(pm)==10)
    previous=json.loads((ROOT.parent/'population'/'population_results.json').read_text())
    for row,m in zip(pop,pm):
        checked('population_identity',row['population_index']==m['population_index'] and row['e_exact']==m['e_exact'] and row['beta_exact']==m['beta_exact'])
        A=np.asarray(m['A']);B=np.asarray(m['B']).reshape(2);reg=m['regression']
        dense=dense_population(A,B)
        error('population_generalized_history_covariance',dense['history_covariance'],reg['history_covariance'],1e-10)
        error('population_y_uprev_covariance',dense['history_covariance'][0,2],row['beta'],1e-12)
        for kind,d in [('current',1),('memory',3)]:
            G=np.hstack((reg['Gz_'+kind],reg['Gu']))
            error('population20independent_dense_regressions',dense[kind],G,1e-10)
            error('population20planner_maps',planner(dense[kind],d),reg['F_'+kind],1e-10)
        audit_row(row,A,B,reg['F_current'],reg['F_memory'],bounds[(row['e_exact'],row['beta_exact'])],'population')
        witness=feedback_cost(A,B,[row['static_witness_gain']])[0]
        error('population_static_witness_costs',witness,row['static_witness_cost'],1e-10)
        checked('population_static_witness_benchmark_agreement',abs(witness-row['J_static_upper'])<1e-8*max(1.,abs(witness)))
        if row['beta']==0:
            old=next(r for r in previous if r['a']==row['a'] and r['e']==row['e'] and r['c']==row['c'])
            for name in NAMES:error('beta0_previous_population_reproduction',row['J_'+name],old['J_'+name],1e-10)
    output={'step':'17B.3','status':'PASS','protocol_sha256':EXPECTED_SHA,
        'checks':CHECKS,'max_relative_errors':METRICS,'primary_events':primary,
        'static_certificate_status':static_audit['status'],'static_certificate_cases':len(static_audit['cases']),
        'audited_learned_controller_outcomes':6400,'audited_population_controller_outcomes':40,
        'audited_learned_planner_maps':3200,'audited_population_dense_regressions':20,
        'independently_refit_predictors':48,'independently_reconstructed_trajectories':12,
        'raw_hashes_verified':800,'raw_bytes':rawbytes,
        'unstable_learned_controller_outcomes':sum(not r['stable'][n] for r in independent for n in NAMES),
        'previous_population_reference_sha256':hashlib.sha256((ROOT.parent/'population'/'population_results.json').read_bytes()).hexdigest(),
        'independent_methods':['Separate held-output periodic realization','Kronecker covariance solve','Augmented planner least squares','Dense joint-Gaussian population regression','Unscaled GELSS raw OLS refits','Direct plant recursion','Binomial tail inversion','Independent rational AR2 cost and separate polynomial/Sturm/interval arithmetic'],
        'limitations':['Controller cost audit is floating point, not an interval proof of each learned-controller cost','Static-class benchmark is exact rational certified with independent algebra and root-count checks','Full raw simulations and raw-data OLS refits use audit samples at replicates0,99,199 in each of4plants; all hashes, outcomes and planners are checked']}
    (ROOT/'audit_structural.json').write_text(json.dumps(output,indent=2)+'\n')
    print(json.dumps({'status':output['status'],'primary_events':primary,'max_relative_errors':METRICS},indent=2))


if __name__=='__main__':main()


