"""Simultaneous Gaussian score event for the planner's fixed contractions.

All source covariance calculations are reused from the preserved Step 12B.
No regression row independence or design-conditioned noise law is assumed.
The output SVD rotations are deterministic population functions and retain
every coordinate.  Matrix projection norms are bounded by Frobenius norms.
"""
from pathlib import Path
import importlib.util
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT/'baseline/mpc_step12b'
if not BASE.exists():BASE=ROOT.parent/'mpc_step12b'

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

st=load('step12b_statistics_preserved',BASE/'statistics/dependent_gaussian.py')
pb=load('step12b_planner_preserved',BASE/'planner/planner_bounds.py')
rg=load('step12c_row_geometry',ROOT/'planner/row_geometry.py')

def build(config,p,H=10):
    model=st.add_task_geometry(st.build(config,p,H),pb)
    geometry=rg.row_geometry(model['planner_constants'],model['Rh'])
    d,m=model['d'],model['m'];groups={}
    for name,J in geometry['maps'].items():
        # Full square orthogonal output rotation.  No rank cutoff is used.
        O,_,_=np.linalg.svd(J,full_matrices=True)
        rotated=O.T@J
        selectors=[];parts=[]
        for row in rotated:
            D=row.reshape(m,d)
            B=np.zeros((d+m,d+m))
            B[d:,:d]=D/2;B[:d,d:]=D.T/2
            selectors.append(B);parts.append(st.variance_parts(model,B))
        groups[name]=dict(J=J,rotation=O,rotated_map=rotated,
                          selectors=selectors,parts=parts,map_norm=st.op(J))
    model['geometry']=geometry;model['groups']=groups
    model['union_count']=len(model['selectors'])+sum(len(g['parts']) for g in groups.values())
    return model

def confidence(model,N,delta=.05):
    if N<1 or not 0<delta<1:raise ValueError('Invalid sample count or failure probability.')
    d,m=model['d'],model['m'];count=model['union_count']
    t=float(np.log(2*count/delta))
    def radius(s):
        return float(np.sqrt(2*st.variance_from_parts(model,s,N)*t)
                     +2*model['K']*s['op']*t/N)
    gram=np.zeros((d,d));score=np.zeros((m,d))
    for (kind,i,j,_),s in zip(model['selectors'],model['selector_stats']):
        b=radius(s)
        if kind=='gram':gram[i,j]=gram[j,i]=b
        else:score[i,j]=b
    rho=st.op(gram);beta=float(np.linalg.norm(score,'fro'))
    groups={}
    for name,g in model['groups'].items():
        variance_components=np.array([np.sqrt(2*st.variance_from_parts(model,s,N)*t) for s in g['parts']])
        operator_components=np.array([2*model['K']*s['op']*t/N for s in g['parts']])
        bounds=variance_components+operator_components
        groups[name]=dict(score_radius=float(np.linalg.norm(bounds)),
                          map_norm=g['map_norm'],coordinate_count=len(bounds),
                          coordinate_radii=bounds.tolist(),
                          coordinate_variance_components=variance_components.tolist(),
                          coordinate_operator_tail_components=operator_components.tolist(),
                          variance_component_norm=float(np.linalg.norm(variance_components)),
                          operator_tail_component_norm=float(np.linalg.norm(operator_components)),
                          gram_correction=None,total=None)
    result=dict(N=int(N),delta=delta,union_count=count,tail_log=t,
                gram_radius=rho,score_radius=beta,dependence_bound=model['K'],
                gram_invertibility_certified=bool(rho<1),projection_bounds=groups,
                first_action_gain_radius=None,normalized_predictor_radius=None,
                full_planner_bound=None)
    if rho>=1:return result
    correction=beta*rho/(1-rho)
    for g in groups.values():
        g['gram_correction']=g['map_norm']*correction
        g['total']=g['score_radius']+g['gram_correction']
    norms={name:g['total'] for name,g in groups.items()}
    full=rg.row_bound(norms,model['geometry']['A_norm'])
    result.update(normalized_predictor_radius=beta/(1-rho),
                  common_gram_correction=correction,
                  first_action_gain_radius=full['bound'],full_planner_bound=full)
    return result

def sufficient_candidate(model,target,delta=.05,score_only=False,cap=10**12):
    """Candidate finder; the returned count is directly evaluated, not necessary."""
    def value(n):
        c=confidence(model,n,delta)
        return c['projection_bounds']['linear']['score_radius'] if score_only else c['first_action_gain_radius']
    def good(n):
        v=value(n);return v is not None and v<target
    lo=0;hi=max(1,model['d'])
    while not good(hi):
        lo=hi;hi*=2
        if hi>cap:return dict(N=None,cap=cap,target=target,score_only=score_only)
    while hi-lo>1:
        mid=(hi+lo)//2
        if good(mid):hi=mid
        else:lo=mid
    return dict(N=hi,target=target,score_only=score_only,
                checked_value=value(hi),previous_value=value(max(1,hi-1)))

