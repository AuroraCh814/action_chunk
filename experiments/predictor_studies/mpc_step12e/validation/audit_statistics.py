"""Independent saved-scatter and scalar paired-score checks for Step12E."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import importlib.util
import json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12d').exists():BASE=ROOT.parent
def load(name,path):
    s=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
ref=load('step12e_paired_independent',HERE/'audit_paired.py')
st=load('step12e_statistical_independent',BASE/'mpc_step12b/statistics/dependent_gaussian.py')

def key(r):
    return (r['scope'],r['plant'],r['p'],r.get('N',r.get('budget_label')),r['rep'],r['source_index'])

def directional_action(model,E):
    q=model['q'];U=model['G'][:,q:];Z=model['G'][:,:q];F=ref.plan(model['G'],q)
    Eu=E[:,q:];Ez=E[:,:q]
    return -np.linalg.solve(np.eye(model['m'])+U.T@U,Eu.T@(Z+U@F)+U.T@(Ez+Eu@F))[0]

def scalar_map(model,ctx):
    values=[]
    for j in range(model['m']*model['d']):
        T=np.zeros((model['m'],model['d']));T.flat[j]=1.
        E=model['Rh']@T@model['Si']
        values.append(float(ctx['gradient']@directional_action(model,E)))
    J=np.array(values);D=J.reshape(model['m'],model['d'])
    B=np.zeros((model['d']+model['m'],)*2)
    B[model['d']:,:model['d']]=D/2;B[:model['d'],model['d']:]=D.T/2
    return J,B

def forcing_selectors(model,pop):
    cov=np.asarray(pop['Sigma_z']);ev,V=np.linalg.eigh((cov+cov.T)/2)
    root=(V*np.sqrt(ev))@V.T
    J=np.zeros((model['q'],model['m']*model['d']))
    for j in range(J.shape[1]):
        T=np.zeros((model['m'],model['d']));T.flat[j]=1.
        df=directional_action(model,model['Rh']@T@model['Si'])
        J[:,j]=df@root
    blocks=[]
    for row in J:
        D=row.reshape(model['m'],model['d']);B=np.zeros((model['d']+model['m'],)*2)
        B[model['d']:,:model['d']]=D/2;B[:model['d'],model['d']:]=D.T/2
        blocks.append(B)
    return blocks

def direct_variance(model,B,N):
    # Explicit finite-lag sum, with iterative state powers after the exact head.
    total=N*float(np.trace(B@B));P=np.eye(len(model['A']))
    for k in range(1,N):
        if k<model['base']:G=model['gam'][k]
        else:
            G=model['L']@P@model['O'];P=P@model['A'].T
        total+=2*(N-k)*float(np.trace(B@G@B@G.T))
    return 2*total/(N*N)

def dense_variance(model,B,N):
    Z=model['transform'];stack=np.block([[Z@st.raw_cov(model['config'],model['items'],j-i)@Z.T for j in range(N)] for i in range(N)])
    selector=np.kron(np.eye(N),B)/N
    return float(2*np.trace(selector@stack@selector@stack))

def main():
    output=json.loads((ROOT/'statistics/statistical_layers_raw.json').read_text())
    summary=json.loads((ROOT/'statistics/statistical_layers_summary.json').read_text())
    source={key(r):r for r in ref.source_records()};out={key(r):r for r in output}
    fail=[];mx={};checks=[]
    def compare(label,a,b,tol=1e-8):
        err=float(np.max(abs(np.asarray(a)-np.asarray(b))));mx[label]=max(mx.get(label,0.),err)
        if err>tol*max(1.,float(np.max(abs(np.asarray(a)))),float(np.max(abs(np.asarray(b))))):fail.append(dict(kind=label,error=err))
    if len(output)!=1600 or set(source)!=set(out):fail.append(dict(kind='metadata_set'))
    for k,r in source.items():
        v=out[k]
        if r['actual']!=v['actual'] or r['n_windows']!=v['n_windows']:fail.append(dict(kind='metadata',key=k))
    configs={c['name']:c for c in ref.core.plants()}
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text())
    with np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz') as z:primary={k:z[k] for k in ['scatter','G_repair']}
    with np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz') as z:supplement={k:z[k] for k in ['scatter','G5']}
    for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
        model=st.build(configs[name],p);ctx=ref.context(configs[name],p,pops[f'{name}_p{p}'])
        J,B=scalar_map(model,ctx)
        forcing_blocks=forcing_selectors(model,pops[f'{name}_p{p}'])
        pg=next(g for g in summary['gradients'] if g['plant']==name)
        compare('scalar_map',J,np.asarray(pg['J']));compare('action_gradient',ctx['gradient'],pg['action_gradient'])
        compare('population_penalty',float((ctx['S']*ctx['c']@ctx['Sigma']@ctx['c'].T).item()),pg['D0'])
        # All reported finite budgets, and independent dense Gaussian stacks.
        groups=[g for g in summary['results'] if g['plant']==name and 'budget_label' in g]
        for g in groups:
            N=g['n_windows'];variance=direct_variance(model,B,N)
            compare('finite_lag_scalar_variance',variance,g['scalar']['exact_score_variance'])
            t=np.log(40.);radius=np.sqrt(2*variance*t)+2*model['K']*np.linalg.norm(B,2)*t/N
            compare('scalar_radius',radius,g['scalar']['marginal_95_scalar_radius'])
            forcing_rms=np.sqrt(sum(direct_variance(model,Q,N) for Q in forcing_blocks))
            compare('forcing_exact_score_rms',forcing_rms,g['projected_radii']['forcing:linear']['exact_score_rms'])
        for N in [1,5,17]:
            a=direct_variance(model,B,N);b=dense_variance(model,B,N)
            compare('dense_scalar_variance',a,b);checks.append(dict(plant=name,p=p,N=N,dense_variance=b,direct_variance=a))
        # Pointwise score identity with a fixed independent vector.
        rng=np.random.default_rng(2026102828+p)
        for _ in range(10):
            v=rng.normal(size=model['d']+model['m']);C=v[model['d']:,None]@v[None,:model['d']]
            compare('scalar_selector',float(v@B@v),float(J@C.ravel()))
        d=model['d'];Si=model['Si'];Ri=model['Ri'];G0=model['G'];Sh=model['Sh']
        data=primary if p==4 else supplement
        for k,r in source.items():
            if r['plant']!=name or r['rep'] not in [0,1,17,63,127,199]:continue
            scatter=data['scatter'][r['source_index']]/r['n_windows']
            Gh=data['G_repair' if p==4 else 'G5'][r['source_index']]
            HH=scatter[:d,:d];YH=scatter[d:,:d]
            A=Si@HH@Si-np.eye(d);C=Ri@(YH-G0@HH)@Si
            T=Ri@(Gh-G0)@Sh;v=out[k]
            compare('gram_norm',np.linalg.norm(A,2),v['gram_norm'])
            compare('gram_min',np.linalg.eigvalsh((A+A.T)/2+np.eye(d))[0],v['gram_min_eigenvalue'])
            compare('score_norm',np.linalg.norm(C),v['score_fro'])
            compare('fit_norm',np.linalg.norm(T),v['fitting_error_fro'])
            compare('inverse_gram_norm',np.linalg.norm(T-C),v['exact_gram_correction_fro'])
            compare('ols_identity',T,np.linalg.solve((np.eye(d)+A).T,C.T).T)
            compare('scalar_score',float(J@C.ravel()),v['scalar_leading_score'])
            compare('scalar_inverse_gram',float(J@(T-C).ravel()),v['scalar_inverse_gram_correction'])
            compare('scalar_fitting',float(J@T.ravel()),v['scalar_linear_predictor_error'])
            # Direct first action differential, retaining physical response weighting.
            for X,label in [(C,'score'),(T-C,'gram_correction'),(T,'total_error')]:
                df=directional_action(model,model['Rh']@X@Si)
                cov=np.asarray(pops[f'{name}_p{p}']['Sigma_z'])
                forcing=np.sqrt(max(0.,float(df@cov@df)))
                compare('forcing_'+label,forcing,v['maps']['forcing:linear'][label])
    result=dict(metadata_records=len(output),unstable_retained=sum(not r['actual']['stable'] for r in output),
                direct_scatter_checks=48,scalar_basis_maps=2,finite_lag_variance_checks=8,dense_stack_checks=len(checks),
                forcing_rms_finite_lag_checks=8,pointwise_selector_checks=20,maximum_absolute_differences=mx,dense_records=checks,failures=fail)
    (HERE/'statistical_audit_checks.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))

if __name__=='__main__':main()
