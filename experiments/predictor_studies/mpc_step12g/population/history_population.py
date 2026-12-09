"""Step 12G population anatomy at the prespecified histories p=1,...,8.

Reuses the exact immutable Step 12A/12B definitions. No fitted trajectory or
learned-controller outcome enters the population certificate or geometry.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import importlib.util
import hashlib
import json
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

a12 = load('step12g_population_memory', BASE / 'mpc_step12a/experiment/step12a_population.py')
b12 = load('step12g_population_response', BASE / 'mpc_step12b/experiment/step12b_evaluate.py')
law = load('step12g_population_training_law', BASE / 'mpc_step12b/statistics/dependent_gaussian.py')
core = a12.core
serialize = b12.serialize
PLANTS = ('coupled_a0.85_v1', 'coupled_a0.85_v10')
HISTORIES = tuple(range(1, 9))

def geometry(config, p):
    cert = a12.build_certificate(config, p, H=10)
    pop = core.population(config, p, H=10)
    actual = core.stationary(config, pop['F'], p, 1)
    if not actual['stable']:
        return cert, None, actual
    response = b12.constants(config, p, cert['U'], cert['B2'])
    return cert, response, actual

def anatomy(config, p, cert, response, actual):
    q = 2*p-1
    record = dict(plant=config['name'], p=p, H=10, repair_execution=1,
        history_feature_count=q, full_predictor_feature_count=q+10,
        predictor_parameter_count=10*(q+10),
        raw_prefix_formula='T=B+H+3; maximal usable windows N_p=B+4-p',
        U=cert['U'], B2=cert['B2'], Dref=cert['Dref'],
        certified_margin=None if cert['U'] is None else cert['B2']-cert['U'],
        population_certificate=cert['beats_h2_floor_certified'],
        memory_small_gain_certified=cert['small_gain_certified'],
        memory_eta=cert['eta']['upper'], memory_kappa=cert['kappa']['upper'],
        memory_forcing_energy=cert['forcing']['E2'],
        forgotten_prior_energy=cert['forcing']['forgotten_prior_energy'],
        gain_mismatch_innovation_energy=sum(cert['forcing']['innovation_energies']),
        innovation_energies=cert['forcing']['innovation_energies'],
        physical_actual=actual,
        memory_forgetting_map=cert['window']['Fp'],
        final_window_gain=cert['window']['gains'][-1],
        stationary_gain=cert['matrices']['L'],
        population_unavailable_reason=None if cert['U'] is not None else 'memory_small_gain_gate',
        exact_geometry_available=response is not None)
    if response is None:
        record['geometry_unavailable_reason']='nominal_deployed_loop_unstable'
        return record
    M,b,Z,Sigma,c,S = [response[k] for k in ('M','b','Z','Sigma','c','S')]
    P=b12.sym(solve_discrete_lyapunov(M.T,S*c.T@c))
    w=S*c+b.T@P@M
    grad=2*w@Sigma@Z.T
    D0=b12.scalar(S*c@Sigma@c.T)
    eig=np.linalg.eigvalsh(response['Gamma'])
    L=law.root(response['Gamma'])
    weighted_gradient=np.linalg.solve(L,grad.T)
    items=[('y',j) for j in range(-p+1,1)]+[('u',j) for j in range(-p+1,0)]+[('u',j) for j in range(10)]+[('y',j) for j in range(1,11)]
    raw=law.raw_cov(config,items);d=q+10
    Sigma_phi=raw[:d,:d];cross=raw[d:,:d]
    G_batch=np.linalg.solve(Sigma_phi,cross.T).T
    R=b12.sym(raw[d:,d:]-G_batch@Sigma_phi@G_batch.T)
    pc=b12.pb.constants(response['population']['G'],q,response['Gamma'],history_factor=L)
    J_gain=b12.pb.normalized_jacobian(pc,law.root(R))
    J_cost=weighted_gradient.T@J_gain
    chi_adjoint=float(np.sqrt(max(0.,b12.scalar(w@Sigma@w.T))))
    chi_response=response['kappa']*float(np.sqrt(max(0.,D0)))
    sensitivity_upper=2*response['kappa']*float(np.sqrt(max(0.,D0)))*response['nu']
    record.update(D0=D0, exact_population_margin=cert['B2']-D0,
        exact_population_below_floor=bool(D0<cert['B2']),
        actual_nominal_rho=actual['rho'], response_kappa=response['kappa'],
        response_alpha=response['nu'], response_beta=response['beta'],
        chi=min(chi_adjoint,chi_response),chi_adjoint=chi_adjoint,chi_response=chi_response,
        action_gradient=grad,weighted_action_gradient=weighted_gradient,
        action_gradient_norm=float(np.linalg.norm(grad)),
        weighted_action_gradient_norm=float(np.linalg.norm(weighted_gradient)),
        weighted_action_gradient_upper=sensitivity_upper,
        weighted_action_gradient_slack=sensitivity_upper-float(np.linalg.norm(weighted_gradient)),
        scalar_predictor_cost_map=J_cost,scalar_predictor_cost_map_norm=float(np.linalg.norm(J_cost)),
        history_covariance=response['Gamma'],
        history_covariance_min_eigenvalue=float(eig[0]),
        history_covariance_max_eigenvalue=float(eig[-1]),
        history_covariance_condition=float(eig[-1]/eig[0]),
        predictor_feature_covariance_min_eigenvalue=float(np.linalg.eigvalsh(Sigma_phi)[0]),
        predictor_feature_covariance_condition=float(np.linalg.cond(Sigma_phi)),
        residual_covariance=R,residual_covariance_trace=float(np.trace(R)),
        response_tail_terms=response['tail']['terms'],
        batch_regression_identity_error=float(np.max(abs(G_batch-response['population']['G']))),
        history_covariance_identity_error=float(np.max(abs(Sigma_phi[:q,:q]-response['Gamma']))),
        positive_cost_vs_physical_penalty_error=abs(D0-actual['D']),
        adjoint_residual=float(np.linalg.norm(P-M.T@P@M-S*c.T@c)),
        nominal_lyapunov_residual=float(np.linalg.norm(Sigma-M@Sigma@M.T-core.augmented(config,p,include_oracle=True)['Xi'])),
        geometry_unavailable_reason=None)
    return record

def main():
    configs={c['name']:c for c in core.plants()}
    population_constants={};full_certificates=[];rows=[];failures=[]
    for name in PLANTS:
        for p in HISTORIES:
            cert,response,actual=geometry(configs[name],p)
            full_certificates.append(cert)
            if response is not None:population_constants[f'{name}_p{p}']=response
            record=anatomy(configs[name],p,cert,response,actual);rows.append(record)
            if response is not None:
                if record['batch_regression_identity_error']>1e-10:failures.append(dict(plant=name,p=p,kind='batch_regression'))
                if record['history_covariance_identity_error']>1e-9:failures.append(dict(plant=name,p=p,kind='history_covariance'))
                if cert['U'] is not None and record['D0']>cert['U']+1e-9:failures.append(dict(plant=name,p=p,kind='population_bound'))
                if record['weighted_action_gradient_slack'] < -1e-10:failures.append(dict(plant=name,p=p,kind='gradient_response_bound'))
            print(name,p,'U',cert['U'],'D0',record.get('D0'),'margin',record['certified_margin'],flush=True)
            # Publish a complete current prefix for the statistical worker.
            (HERE/'population_constants.json').write_text(json.dumps(serialize(population_constants),indent=2))
    checks=[]
    old=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    for key in ['coupled_a0.85_v1_p4','coupled_a0.85_v10_p5']:
        differences={}
        for name in ['U','B2','M','b','Z','Sigma','Gamma','kappa','nu','beta','c','S']:
            differences[name]=float(np.max(abs(np.asarray(population_constants[key][name])-np.asarray(old[key][name]))))
        checks.append(dict(key=key,max_difference=max(differences.values()),differences=differences))
        if max(differences.values())>1e-10:failures.append(dict(kind='prior_reference_constants',key=key,differences=differences))
    (HERE/'population_certificates.json').write_text(json.dumps(serialize(full_certificates),indent=2))
    (HERE/'history_anatomy.json').write_text(json.dumps(serialize(rows),indent=2))
    (HERE/'population_checks.json').write_text(json.dumps(dict(prior_reference_checks=checks,failures=failures,
        all_histories_stable=all(r['physical_actual']['stable'] for r in rows),
        all_history_covariances_positive=all(r['history_covariance_min_eigenvalue']>0 for r in rows),
        maximum_batch_regression_error=max(r['batch_regression_identity_error'] for r in rows),
        maximum_positive_cost_vs_physical_error=max(r['positive_cost_vs_physical_penalty_error'] for r in rows)),indent=2))
    (HERE/'completion_summary.json').write_text(json.dumps(dict(histories_evaluated=len(rows),
        no_new_training_data=True,
        positive_margin_histories={name:[r['p'] for r in rows if r['plant']==name and r['population_certificate']] for name in PLANTS},
        observed_weighted_gradient_decreases={name:all(y['weighted_action_gradient_norm']<x['weighted_action_gradient_norm'] for x,y in zip([r for r in rows if r['plant']==name],[r for r in rows if r['plant']==name][1:])) for name in PLANTS},
        minimum_sensitivity_slack=min(r['weighted_action_gradient_slack'] for r in rows),
        failure_count=len(failures)),indent=2))
    sources=[Path(__file__),BASE/'mpc_step12a/experiment/step12a_population.py',BASE/'mpc_step12b/experiment/step12b_evaluate.py',BASE/'mpc_step12b/statistics/dependent_gaussian.py',BASE/'mpc_step12b/planner/planner_bounds.py',BASE/'mpc_step11/experiment/step11_core.py']
    (HERE/'source_manifest.json').write_text(json.dumps({str(x.relative_to(ROOT)) if x.is_relative_to(ROOT) else str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in sources},indent=2))
    if failures:raise AssertionError(failures)

if __name__=='__main__':main()
