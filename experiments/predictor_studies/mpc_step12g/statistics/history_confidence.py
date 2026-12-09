"""Complete Step 12F uncertainty across prespecified histories.

Unlike the earlier positive-margin-only wrapper, model geometry and learning
allowances are evaluated independently of whether repair has a certified
population advantage. No comparison is certified without the original U.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
BASE = ROOT / 'baseline'
if not (BASE / 'mpc_step12f').exists():
    BASE = ROOT.parent

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

sc = load('step12g_preserved_signed_confidence', BASE / 'mpc_step12f/statistics/signed_cost_confidence.py')
rc, st = sc.rc, sc.st
cc = load('step12g_preserved_signed_cost', BASE / 'mpc_step12f/control/signed_cost_bound.py')
wp = load('step12g_preserved_response_geometry', BASE / 'mpc_step12d/planner/response_geometry.py')

scalar = lambda x: float(np.asarray(x).item())
sym = lambda x: (x + x.T) / 2

def build(config, p, pop=None, H=10):
    """Always build training law; attach stable control geometry if supplied."""
    model = rc.pc.build(config, p, H)
    model.update(pop=pop, control_geometry_available=False)
    if pop is None or not pop.get('stable', True):
        rc.prepare_fast_variances(model)
        return model
    M = np.asarray(pop['M'])
    if max(abs(np.linalg.eigvals(M))) >= 1:
        rc.prepare_fast_variances(model)
        return model
    L = model['Sh'][:model['q'], :model['q']]
    weights = wp.response_weights(pop, L)
    c = model['planner_constants']
    forcing = wp.right_projection_geometry(c, model['Rh'], weights['forcing'], geometry=model['geometry'])
    for name, J in forcing['maps'].items():
        rc.add_group(model, 'forcing:' + name, J)
    for i, W in enumerate(weights['impulses']):
        geometry = wp.right_projection_geometry(c, model['Rh'], W, geometry=model['geometry'])
        for name, J in geometry['maps'].items():
            rc.add_group(model, f'impulse_{i:03d}:' + name, J)
    b, Z = np.asarray(pop['b']), np.asarray(pop['Z'])
    Sigma, row, S = sym(np.asarray(pop['Sigma'])), np.asarray(pop['c']), float(pop['S'])
    P = sym(solve_discrete_lyapunov(M.T, S * row.T @ row))
    w = S * row + b.T @ P @ M
    sigma2 = scalar(w @ Sigma @ w.T)
    if sigma2 < -1e-12:
        raise ValueError('Material negative nominal adjoint variance')
    sigma = float(np.sqrt(max(0., sigma2)))
    gradient = 2 * w @ Sigma @ Z.T
    Wc = np.linalg.solve(L, gradient.T)
    geom = wp.right_projection_geometry(c, model['Rh'], Wc, geometry=model['geometry'])
    D0 = S * scalar(row @ Sigma @ row.T)
    response_chi = float(pop['kappa']) * float(np.sqrt(max(0., D0)))
    chi = min(sigma, response_chi)
    U = pop.get('U')
    margin = float(pop['B2'] - U) if U is not None and np.isfinite(U) else None
    cost = dict(P=P, w=w, sigma_w=sigma, chi=chi, chi_adjoint=sigma,
                chi_response=response_chi, chi_source='adjoint' if sigma <= response_chi else 'response',
                kappa=float(pop['kappa']), D0=D0, U=U, B2=float(pop['B2']),
                certified_margin=margin, action_gradient=gradient, W_cost=Wc,
                J_cost=geom['maps']['linear'], projected_geometry=geom,
                adjoint_residual=float(np.linalg.norm(P-M.T@P@M-S*row.T@row)))
    for name, J in geom['maps'].items():
        rc.add_group(model, 'cost:' + name, J)
    model.update(response_weights=weights, weighted_planner=wp, forcing_geometry=forcing,
                 cost_geometry=cost, control_geometry_available=True)
    rc.prepare_fast_variances(model)
    return model

def confidence(model, N, delta=.05/8, details=False):
    if N < 1 or not 0 < delta < 1:
        raise ValueError('Invalid sample count or probability')
    count = model['union_count']; t = float(np.log(2*count/delta))
    arrays = model['variance_arrays']; variance = rc.variances(model, N)
    vc = np.sqrt(2*variance*t); oc = 2*model['K']*arrays['op']*t/N
    radii = vc+oc
    gram = np.zeros((model['d'], model['d'])); score = np.zeros((model['m'], model['d']))
    for radius, (kind,i,j,_) in zip(radii,model['selectors']):
        if kind == 'gram': gram[i,j]=gram[j,i]=radius
        else: score[i,j]=radius
    rho = st.op(gram); beta=float(np.linalg.norm(score,'fro'))
    correction=beta*rho/(1-rho) if rho<1 else None
    groups={}
    for name,g in model['groups'].items():
        sl=model['group_slices'][name];xi=float(np.linalg.norm(radii[sl]))
        gc=g['map_norm']*correction if correction is not None else None
        item=dict(score_radius=xi,map_norm=g['map_norm'],coordinate_count=sl.stop-sl.start,
                  variance_component_norm=float(np.linalg.norm(vc[sl])),
                  operator_tail_component_norm=float(np.linalg.norm(oc[sl])),
                  gram_correction=gc,total=xi+gc if gc is not None else None)
        if details:
            item.update(coordinate_radii=radii[sl].tolist(), coordinate_variances=variance[sl].tolist())
        groups[name]=item
    result=dict(N=int(N),delta=delta,union_count=count,tail_log=t,gram_radius=rho,
                score_radius=beta,gram_invertibility_certified=bool(rho<1),
                population_margin=None,scalar_score_bound=None,scalar_gram_correction=None,
                planner_remainder=None,forcing_bound=None,loop_bound=None,
                cost_remainder=None,cost_cross_remainder=None,cost_energy_remainder=None,
                total_allowance=None,decision_penalty_upper=None,criterion_ratio=None,
                certificate=False,stability_certified=False,unavailable_reason=None)
    if details: result['projection_bounds']=groups
    if not model['control_geometry_available']:
        result['unavailable_reason']='nominal_control_geometry_unavailable'
        return result
    c=model['cost_geometry'];pop=model['pop'];margin=c['certified_margin']
    action_var_trace=float(np.sum(variance[model['group_slices']['linear']]))
    scalar_var=scalar(variance[model['group_slices']['cost:linear']])
    normg=float(np.linalg.norm(c['W_cost']))
    sensitivity_upper=2*c['kappa']*np.sqrt(max(0.,c['D0']))*pop['nu']
    result.update(population_margin=margin,U=c['U'],B2=c['B2'],D0=c['D0'],
                  exact_scalar_score_variance=scalar_var,
                  exact_action_score_variance_trace=action_var_trace,
                  scalar_variance_gradient_upper=normg**2*action_var_trace,
                  scalar_variance_memory_response_upper=float(sensitivity_upper**2*action_var_trace),
                  scalar_score_bound=groups['cost:linear']['score_radius'],
                  scalar_gram_correction=groups['cost:linear']['gram_correction'])
    if rho>=1:
        result['unavailable_reason']='statistical_gram_gate'
        return result
    allnorm={name:g['total'] for name,g in groups.items()}
    original={name:allnorm[name] for name in model['geometry']['maps']}
    full=rc.rg.row_bound(original,model['geometry']['A_norm'])
    shared={name:original[name] for name in ('b','s','l','a')}
    def projected(prefix):
        vals={name:allnorm[prefix+':'+name] for name in ('q','x','linear')}
        return wp.right_bound(shared,vals,model['geometry']['A_norm'])
    force=projected('forcing')
    impulses=[projected(f'impulse_{i:03d}') for i in range(len(model['response_weights']['impulses']))]
    costplan=projected('cost')
    gain=full['bound'];tau=model['response_weights']['tail_beta']
    ad=force['bound'];au=pop['nu']*gain
    ed=sum(v['bound'] for v in impulses)+tau*gain;eu=pop['beta']*gain
    a=min(ad,au);eta=min(ed,eu)
    result.update(forcing_bound=a,loop_bound=eta,forcing_direct=ad,forcing_uniform=au,
                  loop_direct=ed,loop_uniform=eu,planner_remainder=costplan['remainder'],
                  full_gain_bound=gain,loop_tail_bound=tau*gain)
    if eta>=1:
        result['unavailable_reason']='statistical_loop_gate'
        return result
    cost=cc.cost_remainder(a,eta,c)
    total=groups['cost:linear']['score_radius']+groups['cost:linear']['gram_correction']+costplan['remainder']+cost['total']
    valid_margin=margin is not None and margin>0
    result.update(stability_certified=True,cost_remainder=cost['total'],
                  cost_cross_remainder=cost['cross'],cost_energy_remainder=cost['energy'],
                  total_allowance=total,decision_penalty_upper=c['U']+total if c['U'] is not None else None,
                  criterion_ratio=total/margin if valid_margin else None,
                  certificate=bool(valid_margin and total<margin),
                  unavailable_reason=None if valid_margin else 'population_repair_margin_not_positive')
    return result

def long_run_variances(model):
    """Exact fixed-dimensional limit of N times each Gaussian quadratic variance."""
    a=model['variance_arrays']
    raw=2*(a['t0']+2*np.sum(a['head'],axis=1)+2*np.einsum('ni,ij,nj->n',a['x'],model['resolvent'],a['y']))
    tol=1e-10*max(1.,float(np.max(abs(raw))))
    if np.min(raw)<-tol:raise ValueError('Material negative long-run variance')
    return np.maximum(raw,0.),float(np.min(raw))

def anatomy(model,delta=.05/8):
    q=model['q'];Gamma=model['Sigma'][:q,:q]
    eig=np.linalg.eigvalsh(Gamma); t=float(np.log(2*model['union_count']/delta))
    longrun,rawmin=long_run_variances(model)
    result=dict(p=model['p'],q=q,full_regressor_dimension=model['d'],
                predictor_parameter_count=model['m']*model['d'],union_count=model['union_count'],
                delta_per_history=delta,tail_log=t,dependence_bound=model['K'],
                history_covariance_min_eigenvalue=float(eig[0]),
                history_covariance_max_eigenvalue=float(eig[-1]),
                history_covariance_condition_number=float(eig[-1]/eig[0]),
                regression_residual_trace=float(np.trace(model['R'])),
                minimum_raw_long_run_variance=rawmin,
                whitening_residual=model['whitening_residual'],
                control_geometry_available=model['control_geometry_available'])
    if not model['control_geometry_available']:return result
    c=model['cost_geometry'];idx=model['group_slices']['cost:linear'];v=scalar(longrun[idx])
    coeff=float(np.sqrt(2*v*t));tailcoef=2*model['K']*scalar(model['variance_arrays']['op'][idx])*t
    forcing_sl=model['group_slices']['forcing:linear']
    action_sl=model['group_slices']['linear']
    action_lrv_trace=float(np.sum(longrun[action_sl]))
    normgradient=float(np.linalg.norm(c['W_cost']))
    sensitivity_upper=2*c['kappa']*np.sqrt(max(0.,c['D0']))*model['pop']['nu']
    result.update(U=c['U'],B2=c['B2'],D0=c['D0'],population_margin=c['certified_margin'],
                  action_gradient_norm=float(np.linalg.norm(c['action_gradient'])),
                  normalized_action_gradient_norm=normgradient,
                  normalized_action_gradient_upper=float(sensitivity_upper),
                  action_score_long_run_variance_trace=action_lrv_trace,
                  scalar_lrv_gradient_trace_upper=normgradient**2*action_lrv_trace,
                  scalar_lrv_memory_response_upper=float(sensitivity_upper**2*action_lrv_trace),
                  cost_linear_map_norm=float(np.linalg.norm(c['J_cost'])),
                  cost_score_long_run_variance=v,cost_score_sqrtN_coefficient=coeff,
                  cost_score_inverseN_tail_coefficient=float(tailcoef),
                  forcing_score_long_run_RMS_coefficient=float(np.sqrt(np.sum(longrun[forcing_sl]))),
                  forcing_score_sqrtN_bound_coefficient=float(np.sqrt(2*t*np.sum(longrun[forcing_sl]))),
                  chi=c['chi'],chi_source=c['chi_source'],kappa=c['kappa'],
                  response_energy_multiplier=c['kappa']**2,
                  population_action_to_force=model['pop']['nu'],
                  population_action_to_feedback=model['pop']['beta'],
                  adjoint_residual=c['adjoint_residual'])
    return result
