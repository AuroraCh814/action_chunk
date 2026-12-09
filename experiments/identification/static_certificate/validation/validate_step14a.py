"""Independent floating-point reproduction of historical and exact controllers.

The formal certificates are in analysis/. This audit does not turn floating
agreement of the finite-q and oracle models into an exact equality claim.
"""
from pathlib import Path
import sys, json, hashlib
import numpy as np
from scipy.linalg import solve_discrete_lyapunov

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent / 'matched_memory' / 'theory'))
sys.path.insert(0, str(ROOT.parent / 'matched_memory' / 'identification'))
import controller as c
import innovations_id as ident

s=1359/160; a=.75; b=np.sqrt(s)
plant=dict(A=np.array([[0.,b],[0.,a]]),B=np.array([[0.],[1.]]),
           C=np.array([[1.,0.]]),W=np.diag([.5,1.]),V=np.array([[.5]]))
exact=json.loads((ROOT/'analysis/exact_chunk_certificate.json').read_text())
archived=json.loads((ROOT/'reference/step13_population_witness.json').read_text())
models={'oracle':c.oracle_model(plant),'q20_population':ident.population(plant,q=20,n=2)}
rows={}; max_old=0.; max_exact=0.
for name,model in models.items():
    F=c.planner(model['A'],model['B'],model['C'],H=10)
    gains=b*(F@model['K'])[:2,0]
    rows[name]={'scaled_chunk_gains':gains.tolist(),'controllers':{}}
    for memory,h in [('reset',1),('reset',2),('carry',1)]:
        key=f'{memory}_h{h}'
        r=c.evaluate(plant,model,memory,h,H=10)
        old=archived['models'][name]['controllers'][key]['J']
        max_old=max(max_old,abs(r['J']-old))
        assert r['stable'] and abs(r['J']-old)<1e-11
        rows[name]['controllers'][key]=r
    max_exact=max(max_exact,abs(rows[name]['controllers']['reset_h2']['J']-exact['chunk_cost']['float']))
    assert np.max(np.abs(gains-np.array([x['float'] for x in exact['chunk_gains']])))<1e-12
    assert rows[name]['controllers']['reset_h2']['J']>15.29898973583354

static=json.loads((ROOT/'analysis/static_audit_results.json').read_text())
gstar=np.mean([float(x) for x in static['global_minimizer_g_interval_decimal']])
checks={}
for name,g in [('rational_witness',-.3),('global_optimum',gstar),
               ('original_reset',rows['oracle']['scaled_chunk_gains'][0])]:
    k=g/b; M=plant['A']+plant['B']*k@plant['C']
    P=solve_discrete_lyapunov(M,plant['W']+k*k*.5*(plant['B']@plant['B'].T))
    J=(1+k*k)*(P[0,0]+.5)
    Jr=(160*g*g+1359)*(1429-1609*g)/(13590*(1+g)*(16*g*g-32*g+7))
    assert abs(J-Jr)<1e-11
    checks[name]={'g':g,'k':k,'J_lyapunov':J,'J_rational':Jr,
                  'rho':float(max(abs(np.linalg.eigvals(M)))),
                  'difference':abs(J-Jr)}
assert abs(checks['original_reset']['J_lyapunov']-rows['oracle']['controllers']['reset_h1']['J'])<1e-11
Jc=exact['chunk_cost']['float']; Js=checks['global_optimum']['J_lyapunov']
Jr=rows['oracle']['controllers']['reset_h1']['J']; Jcarry=rows['oracle']['controllers']['carry_h1']['J']
out=dict(scope='one original plant; no new samples, sweeps, or chunk retuning',
         population_models=rows,static_checks=checks,
         max_archived_cost_error=max_old,max_exact_chunk_cost_error=max_exact,
         gaps=dict(chunk_minus_best_static=Jc-Js,reset_minus_chunk=Jr-Jc,
                   reset_minus_best_static=Jr-Js,best_static_minus_carry=Js-Jcarry),
         all_checks_passed=True,
         finite_q_limit='Numerical agreement is not a proof of exact finite-q/oracle equality.')
(ROOT/'validation/validation_results.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps({k:out[k] for k in ['max_archived_cost_error','max_exact_chunk_cost_error','gaps','all_checks_passed']},indent=2))

if __name__=='__main__':
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    xs=np.linspace(-.67,.04,700)
    ys=(160*xs**2+1359)*(1429-1609*xs)/(13590*(1+xs)*(16*xs**2-32*xs+7))
    fig,ax=plt.subplots(figsize=(6.5,3.05),layout='constrained')
    ax.plot(xs,ys,color='#143d59',lw=2,label='Static controller cost')
    ax.axhline(Jc,color='#b56b29',ls='--',lw=1.7,label='Frozen two action chunk')
    ax.axhline(Jcarry,color='#6b7075',ls=':',lw=1.5,label='Carried estimator, one step')
    for label,key,color,dx,dy in [('Original gain','original_reset','#9b2c2c',-.08,.35),
                                ('Best static gain','global_optimum','#217148',.025,.28)]:
        item=checks[key]
        ax.scatter(item['g'],item['J_lyapunov'],color=color,s=30,zorder=4)
        ax.annotate(label,(item['g'],item['J_lyapunov']),xytext=(item['g']+dx,item['J_lyapunov']+dy),fontsize=9,color=color)
    ax.set(xlabel=r'Scaled gain $g=\sqrt{s}\,k$',ylabel='Stationary cost per step',ylim=(14.5,19.5),xlim=(-.67,.04))
    ax.spines[['top','right']].set_visible(False)
    ax.grid(alpha=.17)
    ax.legend(fontsize=8,loc='upper center',frameon=False)
    (ROOT/'figures').mkdir(exist_ok=True)
    fig.savefig(ROOT/'figures/static_cost_comparison.pdf')
    fig.savefig(ROOT/'figures/static_cost_comparison.png',dpi=170)
