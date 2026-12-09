"""Frozen primary experiment. Run with OPENBLAS_NUM_THREADS=1.

Creates 9,600 shared-data rows, each comparing four controllers.
"""
from pathlib import Path
import os
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key] = '1'
import json
import time
import hashlib
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from scipy.stats import beta
from step11_core import *

HERE = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def freeze_protocol():
    protocol = dict(stage='Step 11 primary intervention comparison', frozen_before_results=True,
        H=H, execution_lengths=list(HS), histories={'short': 1, 'repair': 4},
        training_windows=list(NS), replications=REPS, master_seed=MASTER_SEED,
        data_design='One stationary Gaussian exploration trajectory per plant and replicate; iid N(0,1) inputs; common t=3,...,N+2 windows; nested N.',
        fitting='Unregularized full direct multistep OLS, both history and all future-input coefficients learned; same full fit for h=1 and h=2.',
        repair='Prespecified p=4 observations and three actual intervening past inputs. No hidden-state labels or oracle model in fitting.',
        primary_gap='Gamma_N = J(short,h=2) - J(repair,h=1). Negative favors execution adjustment.',
        secondary_gaps=['J(short,2)-J(short,1)', 'J(repair,2)-J(repair,1)'],
        evaluation='Auditor-only exact stationary Lyapunov moments. Standard finite-H planner in learned experiment. Riccati-corrected population diagnostic separately labeled.',
        instability='All unstable controllers retained, J=null. Finite-cost means only describe explicitly reported stable subset; no unconditional finite learned-cost expectation claimed.',
        uncertainty='Independent replicates, same-trajectory paired contrasts. Pointwise exact Clopper-Pearson intervals for prespecified event frequencies; no simultaneous or deployed-data-only selector claim.',
        sign_tolerance='1e-9 * max(1, abs(costs)); numerical ties retained. Independent validation escalates near-zero values.',
        numerical_checks='Stationary covariance Lyapunov residual, PSD check, spectral radius, direct oracle-decomposition residual. No 16-leaf numerical enclosure cap applies to auditor costs.',
        acceptance_criteria=['Retain all 12 plants and all 200 fits per N regardless of outcome.',
            'Exact same raw trajectory and eligible windows for both histories, same fit across h.',
            'Reconstruct all saved fits from sufficient statistics; check timing and cost by independent evaluator.',
            'Report stability before costs; full 2x2 table and paired Gamma distributions.',
            'Test whether learned repair penalty below B2 explains dominance; count failures without retuning.',
            'Keep finite-data evidence, population corrected benchmark, and selection guarantees distinct.'],
        configs=plants(), source_sha256={name:sha(HERE/name) for name in ('step11_core.py','run_step11.py')})
    path = HERE/'protocol_step11.json'
    if path.exists():
        existing = json.loads(path.read_text())
        if existing != protocol:
            raise RuntimeError('Protocol exists with different contents; do not silently retune.')
    else:
        path.write_text(json.dumps(protocol, indent=2)+'\n')
    return protocol


def population_run():
    output = []
    for config in plants():
        o = oracle(config)
        row = dict(case=config['name'], config=config, Jstar=o['Jstar'], B2=missed_feedback(config,2,o), methods={})
        for p in PS:
            pop = population(config,p)
            method = dict(p=p,G=pop['G'].tolist(),F=pop['F'].tolist(),Fcorrected=pop['Fcorrected'].tolist(),Lp=pop['Lp'].tolist())
            for planname, F in [('standard',pop['F']),('corrected',pop['Fcorrected'])]:
                method[planname] = {f'h{h}':stationary(config,F,p,h,o=o) for h in HS}
            row['methods']['short' if p==1 else 'repair'] = method
        for planname in ('standard','corrected'):
            s = row['methods']['short'][planname]; r = row['methods']['repair'][planname]
            row[planname] = dict(Gamma=s['h2']['J']-r['h1']['J'],short_delta=s['h2']['J']-s['h1']['J'],
                repair_delta=r['h2']['J']-r['h1']['J'],repair_D=r['h1']['D'],
                repair_below_B2=r['h1']['D'] < row['B2'])
        output.append(row)
    (HERE/'step11_population.json').write_text(json.dumps(output,indent=2)+'\n')
    return output


def run_case(case_index):
    config = plants()[case_index]
    o = oracle(config)
    records=[]; scatters=[]; gs=[]; gr=[]; fs=[]; fr=[]
    for rep in range(REPS):
        outputs, inputs = trajectory(config, case_index, rep)
        data = windows(outputs, inputs)
        for N in NS:
            scatter = data[:N].T @ data[:N]
            row=dict(case=config['name'],case_index=case_index,group=config['group'],rep=rep,N=N,
                     seed_entropy=[MASTER_SEED,case_index,rep],controllers={})
            saved={}
            for p, name in [(1,'short'),(4,'repair')]:
                G,F,cond = fit_from_scatter(scatter,p)
                saved[name]=(G,F)
                row['controllers'][name]=dict(p=p,gram_condition=cond,
                    h1=stationary(config,F,p,1,o=o),h2=stationary(config,F,p,2,o=o))
            s,r=row['controllers']['short'],row['controllers']['repair']
            both=s['h2']['stable'] and r['h1']['stable']
            gap=s['h2']['J']-r['h1']['J'] if both else None
            tol=1e-9*max(1.,abs(s['h2']['J']),abs(r['h1']['J'])) if both else None
            if both:
                status='chunk_wins' if gap < -tol else 'repair_wins' if gap > tol else 'numerical_tie'
            elif s['h2']['stable']:
                status='repair_unstable'
            elif r['h1']['stable']:
                status='chunk_unstable'
            else:
                status='both_unstable'
            row.update(Gamma=gap,pair_status=status,
                repair_below_B2=bool(r['h1']['stable'] and r['h1']['D'] < missed_feedback(config,2,o)),
                B2=missed_feedback(config,2,o))
            records.append(row);scatters.append(scatter)
            gs.append(saved['short'][0]);fs.append(saved['short'][1]);gr.append(saved['repair'][0]);fr.append(saved['repair'][1])
    arrays={k:np.array(v) for k,v in [('scatter',scatters),('G_short',gs),('F_short',fs),('G_repair',gr),('F_repair',fr)]}
    return case_index,records,arrays


def binomial_interval(k,n,alpha=.05):
    return [float(beta.ppf(alpha/2,k,n-k+1)) if k else 0.,
            float(beta.ppf(1-alpha/2,k+1,n-k)) if k<n else 1.]


def descriptive(values):
    x=np.asarray(values)
    if not len(x):return None
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),
                sd=float(x.std(ddof=1)) if len(x)>1 else None,
                q05=float(np.quantile(x,.05)),q95=float(np.quantile(x,.95)),
                min=float(x.min()),max=float(x.max()))


def summarize(records):
    from collections import Counter
    groups=[]
    for config in plants():
        for N in NS:
            rr=[r for r in records if r['case']==config['name'] and r['N']==N]
            counts=dict(Counter(r['pair_status'] for r in rr))
            paired=[r for r in rr if r['Gamma'] is not None]
            wins=counts.get('chunk_wins',0)+counts.get('repair_unstable',0)
            repairwins=counts.get('repair_wins',0)+counts.get('chunk_unstable',0)
            summary=dict(case=config['name'],group=config['group'],N=N,total=len(rr),pair_counts=counts,
                chunk_preferable_including_repair_instability=wins,
                chunk_preferable_probability_pointwise_95CI=binomial_interval(wins,len(rr)),
                repair_preferable_including_chunk_instability=repairwins,
                Gamma_on_both_stable=descriptive([r['Gamma'] for r in paired]),
                repair_below_B2=sum(r['repair_below_B2'] for r in rr),controllers={})
            if len(paired)>1:
                x=np.array([r['controllers']['short']['h2']['J'] for r in paired])
                y=np.array([r['controllers']['repair']['h1']['J'] for r in paired])
                summary['paired_cost_covariance']=float(np.cov(x,y)[0,1])
                summary['paired_cost_correlation']=float(np.corrcoef(x,y)[0,1])
                summary['gap_variance']=float(np.var(x-y,ddof=1))
                summary['marginal_variance_sum']=float(np.var(x,ddof=1)+np.var(y,ddof=1))
            for name in ('short','repair'):
                summary['controllers'][name]={}
                for h in HS:
                    vals=[r['controllers'][name][f'h{h}'] for r in rr]
                    good=[v for v in vals if v['stable']]
                    summary['controllers'][name][f'h{h}']=dict(stable=len(good),unstable=len(vals)-len(good),
                        cost_on_stable=descriptive([v['J'] for v in good]),
                        rho=descriptive([v['rho'] for v in vals]))
                both=[r['controllers'][name] for r in rr if all(r['controllers'][name][f'h{h}']['stable'] for h in HS)]
                deltas=[r['h2']['J']-r['h1']['J'] for r in both]
                summary['controllers'][name]['delta_on_both_stable']=descriptive(deltas)
                summary['controllers'][name]['h2_wins_both_stable']=sum(d < -1e-9 for d in deltas)
            groups.append(summary)
    controls=[c[f'h{h}'] for r in records for c in r['controllers'].values() for h in HS]
    good=[c for c in controls if c['stable']]
    return dict(total_rows=len(records),total_controller_evaluations=len(controls),
        unstable_controllers=len(controls)-len(good),
        max_lyapunov_residual=max(c['lyapunov_residual'] for c in good),
        max_decomposition_absolute_error=max(abs(c['decomposition_error']) for c in good),
        max_decomposition_relative_error=max(abs(c['decomposition_error'])/max(1,c['J']) for c in good),
        max_regret_identity_relative_error=max(abs(c['regret_identity_error'])/max(1,c['J']) for c in good),
        minimum_covariance_eigenvalue=min(c['covariance_min_eigenvalue'] for c in good),groups=groups)


def main():
    start=time.perf_counter();protocol=freeze_protocol()
    pop=population_run()
    print('Protocol frozen; population evaluated.',flush=True)
    results=[]
    with ProcessPoolExecutor(max_workers=3) as pool:
        for ci,rr,arr in pool.map(run_case,range(len(plants()))):
            results.append((ci,rr,arr))
            print(f'Completed {ci+1}/{len(plants())}: {plants()[ci]["name"]}',flush=True)
    results.sort(key=lambda x:x[0])
    records=[]
    for _,rr,_ in results:
        for r in rr:r['index']=len(records);records.append(r)
    arrays={k:np.concatenate([a[k] for _,_,a in results]) for k in results[0][2]}
    arrays.update(case_index=np.array([r['case_index'] for r in records]),rep=np.array([r['rep'] for r in records]),N=np.array([r['N'] for r in records]))
    np.savez_compressed(HERE/'step11_fits_statistics.npz',**arrays)
    with (HERE/'step11_raw.jsonl').open('w') as f:
        for r in records:f.write(json.dumps(r,separators=(',',':'))+'\n')
    summary=summarize(records);summary['wall_seconds']=time.perf_counter()-start
    summary['protocol_sha256']=sha(HERE/'protocol_step11.json')
    (HERE/'step11_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='groups'},indent=2),flush=True)


if __name__=='__main__':main()
