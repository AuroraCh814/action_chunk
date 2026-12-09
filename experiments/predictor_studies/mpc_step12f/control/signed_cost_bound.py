"""Complete signed repair cost bound from the preserved response geometry.

All population quantities and response constants are fixed before training.
This module supplies deterministic maps and finite remainders; the statistical
module must provide one simultaneous event for every radius it inserts here.
"""
from pathlib import Path
import importlib.util
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists():BASE=ROOT.parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

rg=load('step12f_preserved_projection',BASE/'mpc_step12d/planner/response_geometry.py')
norm=lambda x:float(np.linalg.norm(x))
scalar=lambda x:float(np.asarray(x).item())
sym=lambda x:(x+x.T)/2

def build_cost_geometry(model,pop):
    """Fixed scalar cost direction in the model's normalized OLS coordinates."""
    M=np.asarray(pop['M']);b=np.asarray(pop['b']);Z=np.asarray(pop['Z'])
    Sigma=sym(np.asarray(pop['Sigma']));c=np.asarray(pop['c']);S=float(pop['S'])
    P=sym(solve_discrete_lyapunov(M.T,S*c.T@c))
    w=S*c+b.T@P@M
    sigma2=scalar(w@Sigma@w.T)
    if sigma2 < -1e-12:raise ValueError('Material negative nominal w variance.')
    sigma_w=float(np.sqrt(max(0.,sigma2)))
    gradient=2*w@Sigma@Z.T
    q=model['q'];L=model['Sh'][:q,:q]
    W=np.linalg.solve(L,gradient.T)
    projected=rg.right_projection_geometry(model['planner_constants'],model['Rh'],W,
                                            geometry=model['geometry'])
    D0=S*scalar(c@Sigma@c.T)
    margin=float(pop['B2']-pop['U'])
    if margin<=0:raise ValueError('The unchanged certified population margin must be positive.')
    response_chi=float(pop['kappa'])*float(np.sqrt(max(0.,D0)))
    chi=min(sigma_w,response_chi)
    return dict(P=P,w=w,sigma_w=sigma_w,sigma_w_squared=sigma2,
                chi=chi,chi_adjoint=sigma_w,chi_response=response_chi,
                chi_source='adjoint' if sigma_w<=response_chi else 'response',
                kappa=float(pop['kappa']),r=S+scalar(b.T@P@b),
                action_gradient=gradient,W_cost=W,J_cost=projected['maps']['linear'],
                projected_geometry=projected,D0=D0,U=float(pop['U']),B2=float(pop['B2']),
                certified_margin=margin,actual_population_margin=float(pop['B2']-D0),
                adjoint_residual=norm(P-M.T@P@M-S*c.T@c),
                cost_map_norm=float(np.linalg.norm(projected['maps']['linear'],2)),
                scalar_weight_norm=norm(W),history_factor=L)

def cost_remainder(a,eta,c):
    """Finite bound on |Dhat-D0-linear_action| with stability from eta<1.

    The cost-energy identity keeps the full quadratic output change. It gives
    R <= 2 chi eta a/(1-eta) + kappa^2 [a/(1-eta)]^2,
    with chi=min(sigma_w,kappa*sqrt(D0)).
    The scalar action linear term is evaluated before this absolute remainder.
    """
    a=float(a);eta=float(eta)
    if a<0 or eta<0:raise ValueError('Response upper bounds must be nonnegative.')
    if eta>=1:return dict(valid=False,total=None,cross=None,energy=None,cross_correction=None,energy_correction=None,
                          action_rms_bound=None,reason='Response loop upper bound reaches one.')
    d=a/(1-eta)
    cross=2*c['chi']*eta*d
    energy=c['kappa']**2*d*d
    return dict(valid=True,total=float(cross+energy),cross=float(cross),energy=float(energy),cross_correction=float(cross),
                energy_correction=float(energy),action_rms_bound=float(d),reason=None)

def scalar_planner_bound(shared,projected,c):
    """Projected finite planner bound; use its remainder in the cost chain."""
    return rg.right_bound(shared,projected,c['projected_geometry']['A_norm'])

def complete_bound(score_upper,gram_remainder,planner_remainder,a,eta,c):
    """Compose every correction with the unchanged certified population margin.

    score_upper can be a signed realized statistic, or a justified statistical
    upper bound. The input source determines whether this is retrospective or
    a probability guarantee. No data-only interpretation is supplied here.
    """
    gram=float(gram_remainder);planner=float(planner_remainder)
    if min(gram,planner)<0:raise ValueError('Learning corrections must be nonnegative.')
    cost=cost_remainder(a,eta,c)
    if not cost['valid']:
        return dict(valid=False,stability_certified=False,cost_remainder=cost,
                    cost_gap_upper=None,penalty_upper=None,certificate=False,
                    margin=c['certified_margin'],ratio=None)
    upper=float(score_upper+gram+planner+cost['total'])
    return dict(valid=True,stability_certified=True,score_upper=float(score_upper),
                gram_remainder=gram,planner_remainder=planner,cost_remainder=cost,
                total_remainder=float(gram+planner+cost['total']),cost_gap_upper=upper,
                penalty_upper=float(c['U']+upper),certificate=bool(upper<c['certified_margin']),
                margin=c['certified_margin'],ratio=upper/c['certified_margin'])

def realized_scalar_planner(T,model,c):
    """Exact projected linear term and proved nonlinear remainder on one fit."""
    values=rg.old.projected_quantities(T,model['planner_constants'],model['Rh'])
    shared={name:norm(values[name]) for name in ('b','s','l','a')}
    W=c['W_cost']
    projected={name:norm(values[name]@W) for name in ('q','x','linear')}
    bound=scalar_planner_bound(shared,projected,c)
    D=values['b'];Slin=values['s'];Mp=np.eye(len(D))+Slin+D.T@D
    actual=-values['v']@np.linalg.solve(Mp,values['x']+D.T@values['q'])@W
    linear=scalar(values['linear']@W)
    remainder=scalar(actual)-linear
    return dict(shared=shared,projected=projected,bound=bound,
                linear_predictor=linear,linear_action=scalar(actual),
                actual_remainder=remainder,remainder_slack=bound['remainder']-abs(remainder),
                map_identity_error=abs(linear-scalar(c['J_cost']@np.asarray(T).ravel())))
