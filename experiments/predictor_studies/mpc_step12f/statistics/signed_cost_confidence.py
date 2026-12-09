"""Complete fixed-N signed repair cost allowance on one joint Gaussian event.

The statistical law, full OLS predictor, and population margins are unchanged.
All previous response selectors and the new scalar-cost planner selectors are
covered by one event. No leading-only quantity is called a cost certificate.
"""
from pathlib import Path
import importlib.util
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists():BASE=ROOT.parent

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

rc=load('step12f_preserved_response_confidence',BASE/'mpc_step12d/statistics/response_confidence.py')
st=rc.st

def build(config,p,pop,H=10):
    model=rc.build(config,p,pop,H)
    control=load('step12f_signed_cost_control',ROOT/'control/signed_cost_bound.py')
    geometry=control.build_cost_geometry(model,pop)
    previous_count=model['union_count']
    for name,J in geometry['projected_geometry']['maps'].items():
        rc.add_group(model,'cost:'+name,J)
    rc.prepare_fast_variances(model)
    model.update(cost_geometry=geometry,cost_control=control,
                 step12d_union_count=previous_count)
    return model

def confidence(model,N,delta=.05,details=True):
    # Calling the prior formula after adding groups reevaluates EVERY radius
    # under the enlarged event; it does not append separately95% statements.
    response=rc.confidence(model,N,delta,details=details)
    c=model['cost_geometry'];groups=response['projection_bounds']
    leading=groups['cost:linear'];margin=c['certified_margin']
    result=dict(N=int(N),delta=delta,union_count=model['union_count'],
        previous_step12d_union_count=model['step12d_union_count'],
        tail_log=response['tail_log'],gram_radius=response['gram_radius'],
        score_radius=response['score_radius'],
        gram_invertibility_certified=response['gram_invertibility_certified'],
        scalar_score_bound=leading['score_radius'],
        scalar_gram_correction=leading['gram_correction'],
        scalar_leading_only_ratio=leading['score_radius']/margin,
        certified_margin=margin,U=model['pop']['U'],B2=model['pop']['B2'],
        planner_remainder=None,cost_remainder=None,cost_cross_remainder=None,
        cost_energy_remainder=None,total_allowance=None,criterion_ratio=None,
        decision_penalty_upper=None,certified=False,stability_certified=False,
        old_response_criterion_ratio=response['criterion_ratio'],
        old_response_certified=response['certified'],
        old_response_penalty_upper=response['decision_penalty_upper'],
        forcing_bound=response['forcing_bound'],loop_bound=response['loop_bound'],
        response=response)
    if not response['gram_invertibility_certified']:
        result['unavailable_reason']='statistical_gram_gate'
        return result
    shared={name:groups[name]['total'] for name in ('b','s','l','a')}
    projected={name:groups['cost:'+name]['total'] for name in ('q','x','linear')}
    planner=model['weighted_planner'].right_bound(shared,projected,model['geometry']['A_norm'])
    result['planner_remainder']=planner['remainder']
    result['scalar_planner_bound']=planner
    a=response['forcing_bound'];eta=response['loop_bound']
    if eta>=1:
        result['unavailable_reason']='statistical_response_loop_gate'
        return result
    cost=model['cost_control'].cost_remainder(a,eta,c)
    result.update(stability_certified=True,cost_remainder=cost['total'],
        cost_cross_remainder=cost['cross'],cost_energy_remainder=cost['energy'],
        cost_remainder_components=cost)
    allowance=leading['score_radius']+leading['gram_correction']+planner['remainder']+cost['total']
    result.update(total_allowance=allowance,criterion_ratio=allowance/margin,
        decision_penalty_upper=model['pop']['U']+allowance,
        certified=bool(allowance<margin),unavailable_reason=None,
        decomposition=dict(signed_score=leading['score_radius'],
             inverse_gram=leading['gram_correction'],
             scalar_planner=planner['remainder'],
             cost_cross=cost['cross'],cost_energy=cost['energy']))
    return result

def sufficient_candidate(model,delta=.05,old_response=False,cap=10**12):
    def good(n):
        c=confidence(model,n,delta,details=False)
        return c['old_response_certified'] if old_response else c['certified']
    lo=0;hi=model['d']
    while not good(hi):
        lo=hi;hi*=2
        if hi>cap:return dict(N=None,cap=cap,old_response=old_response)
    while hi-lo>1:
        mid=(hi+lo)//2
        if good(mid):hi=mid
        else:lo=mid
    now=confidence(model,hi,delta,details=False)
    prev=confidence(model,max(1,hi-1),delta,details=False)
    key='old_response_criterion_ratio' if old_response else 'criterion_ratio'
    return dict(N=hi,old_response=old_response,checked_value=now[key],previous_value=prev[key],
        interpretation='Deterministic population search followed by direct evaluation; no global minimality or necessary sample-size claim.')
