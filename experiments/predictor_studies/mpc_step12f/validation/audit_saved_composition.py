"""Independent saved-fit composition and metadata checks for Step 12F."""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
import importlib.util,json
import numpy as np

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;BASE=ROOT/'baseline'
if not (BASE/'mpc_step12e').exists():BASE=ROOT.parent
def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
pair=load('step12f_saved_pair_independent',BASE/'mpc_step12e/validation/audit_paired.py')
law=load('step12f_saved_law_independent',BASE/'mpc_step12b/statistics/dependent_gaussian.py')
maps=load('step12f_saved_maps_independent',HERE/'audit_statistics.py')
def scalar(x):return float(np.asarray(x).item())
def key(r):return pair.key(r)

def main():
    source=pair.source_records();records=[json.loads(s) for s in (ROOT/'control/signed_cost_rows.jsonl').read_text().splitlines()]
    source_map={key(r):r for r in source};out={key(r):r for r in records}
    prior={key(r):r for r in json.loads((BASE/'mpc_step12d/validation/learned_response_checks.json').read_text())}
    constants=json.loads((ROOT/'control/signed_cost_summary.json').read_text())['constants']
    pops=json.loads((BASE/'mpc_step12b/experiment/population_constants.json').read_text());configs={r['name']:r for r in pair.core.plants()}
    fail=[];errors={};direct_count=0
    def compare(label,a,b,tol=1e-8):
        aa=np.asarray(a);bb=np.asarray(b);err=float(np.max(abs(aa-bb)));errors[label]=max(errors.get(label,0.),err)
        if err>tol*max(1.,float(np.max(abs(aa))),float(np.max(abs(bb)))):fail.append(dict(kind=label,error=err))
    if set(source_map)!=set(out):fail.append(dict(kind='record_set'))
    for k,r in source_map.items():
        z=out[k]
        if z['actual']!=r['actual'] or z['n_windows']!=r['n_windows'] or z['stable']!=r['actual']['stable']:fail.append(dict(kind='metadata',key=k))
        if z['step12d_certificate']!=prior[k]['certificate']:fail.append(dict(kind='old_certificate',key=k))
        pop=pops[f"{r['plant']}_p{r['p']}"]
        for label in ['exact_action_certificate','exact_gram_projected_certificate','global_gram_projected_certificate']:
            b=z[label]
            if b is not None and b['valid']:
                total=b['score_upper']+b['gram_remainder']+b['planner_remainder']+b['cost_remainder']['total']
                compare('arithmetic_composition',total,b['cost_gap_upper'])
                correct=bool(total<pop['B2']-pop['U'])
                if b['certificate']!=correct:fail.append(dict(kind='certificate_arithmetic',key=k,route=label))
                if correct and not (r['actual']['stable'] and r['actual']['D']<pop['B2']):fail.append(dict(kind='actual_certificate_contradiction',key=k,route=label))
                if r['actual']['stable'] and pop['U']+total<r['actual']['D']-1e-8:fail.append(dict(kind='full_upper_contradiction',key=k,route=label))
    with np.load(BASE/'mpc_step11/experiment/step11_fits_statistics.npz') as z:primary={k:z[k] for k in ['scatter','G_repair']}
    with np.load(BASE/'mpc_step12b/experiment/supplemental_fits.npz') as z:supplement={k:z[k] for k in ['scatter','G5']}
    for name,p in [('coupled_a0.85_v1',4),('coupled_a0.85_v10',5)]:
        pop=pops[f'{name}_p{p}'];ctx=pair.context(configs[name],p,pop);model=law.build(configs[name],p)
        fixed,W=maps.independent_cost_maps(model,ctx);J=fixed['linear'].ravel();Jnorm=np.linalg.norm(J)
        sig=np.sqrt(scalar(ctx['w']@ctx['Sigma']@ctx['w'].T));D0=scalar(ctx['S']*ctx['c']@ctx['Sigma']@ctx['c'].T);chi=min(sig,pop['kappa']*np.sqrt(D0))
        cc=next(c for c in constants if c['plant']==name)
        compare('population_sigma_w',sig,cc['sigma_w']);compare('population_chi',chi,cc['chi']);compare('population_D0',D0,cc['D0'])
        q=model['q'];h=model['m'];G0=model['G'];U=G0[:,q:];Z=G0[:,:q];F=pair.plan(G0,q);A0=np.eye(h)+U.T@U
        eig,V=np.linalg.eigh(A0);C0=(V/np.sqrt(eig))@V.T;v=C0[:,0];L=model['Sh'][:q,:q]
        data=primary if p==4 else supplement
        for r in source:
            if r['plant']!=name or r['rep'] not in [0,1,17,63,127,199]:continue
            z=out[key(r)];d=model['d'];cov=data['scatter'][r['source_index']]/r['n_windows']
            G=data['G_repair' if p==4 else 'G5'][r['source_index']]
            HH=cov[:d,:d];YH=cov[d:,:d]
            A=model['Si']@HH@model['Si']-np.eye(d);score=model['Ri']@(YH-G0@HH)@model['Si']
            T=model['Ri']@(G-G0)@model['Sh'];Eu=G[:,q:]-U;Ez=G[:,:q]-Z
            Q=(Ez+Eu@F)@L;X=C0@(Eu.T@(Z+U@F)@L+U.T@Q);D=Eu@C0;S1=(U@C0).T@D+D.T@(U@C0)
            b=np.linalg.norm(D);s=np.linalg.norm(S1);ell=np.linalg.norm(S1@v);dv=np.linalg.norm(D@v);qq=np.linalg.norm(Q@W);xx=np.linalg.norm(X@W)
            opts=[eig[-1]]
            if s<1:opts.append(1/(1-s))
            if b<1:opts.append(1/(1-b)**2)
            rem=dv*qq+(ell+b*dv)*min(opts)*(xx+b*qq)
            rawscore=float(J@score.ravel());gram=float(J@(T-score).ravel());rho=np.linalg.norm(A,2)
            uniform=Jnorm*np.linalg.norm(score)*rho/(1-rho) if rho<1 else None
            compare('signed_score',rawscore,z['score']);compare('signed_gram',gram,z['gram_signed']);compare('planner_remainder',rem,z['planner_remainder_bound'])
            compare('linear_predictor',float(J@T.ravel()),z['linear_predictor'])
            df=pair.plan(G,q)[0]-ctx['f0'];compare('linear_action',float(ctx['gradient']@df),z['linear_action'])
            if uniform is not None:compare('global_gram_remainder',uniform,z['gram_global_bound'])
            force=prior[key(r)]['forcing_bound'];eta=prior[key(r)]['loop_bound']
            if eta<1:
                amp=force/(1-eta);cost=2*chi*eta*amp+pop['kappa']**2*amp**2
                compare('projected_cost_remainder',cost,z['projected_cost_remainder_bound']['total'])
                total=rawscore+abs(gram)+rem+cost
                compare('exact_gram_total',total,z['exact_gram_projected_certificate']['cost_gap_upper'])
                if uniform is not None:compare('global_gram_total',rawscore+uniform+rem+cost,z['global_gram_projected_certificate']['cost_gap_upper'])
            direct_count+=1
    report=dict(metadata_records=len(records),unstable_retained=sum(not r['stable'] for r in records),
                direct_scatter_and_composition_checks=direct_count,maximum_absolute_differences=errors,failures=fail)
    (HERE/'saved_composition_checks.json').write_text(json.dumps(report,indent=2));print(json.dumps(report,indent=2))

if __name__=='__main__':main()
