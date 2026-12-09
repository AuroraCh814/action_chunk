"""Evaluation stage: true plant is introduced only after selected_gains is saved."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
ROOT=Path(__file__).resolve().parents[1]

def true_static(k):
    s=1359/160;a=.75;b=np.sqrt(s)
    A=np.array([[0.,b],[0.,a]]);B=np.array([[0.],[1.]]);C=np.array([[1.,0.]])
    M=A+(B*k)@C;rho=float(max(abs(np.linalg.eigvals(M))))
    if not rho<1:return {'stable':False,'J':None,'rho':rho,'status':'true_plant_unstable'}
    Q=np.diag([.5,1.])+.5*k*k*(B@B.T)
    P=solve_discrete_lyapunov(M,Q);P=(P+P.T)/2
    residual=float(np.linalg.norm(P-M@P@M.T-Q)/max(1.,np.linalg.norm(P)))
    J=float((1+k*k)*(P[0,0]+.5))
    assert residual<1e-8 and J>0
    return {'stable':True,'J':J,'rho':rho,'status':'stable','lyapunov_residual':residual}

def main():
    selected=json.loads((ROOT/'results/selected_gains.json').read_text())
    refs=json.loads((ROOT/'reference/archived_comparators.json').read_text())
    outcomes=[]
    for r in selected['rows']:
        old=refs[f"{r['rep']}:{r['B']}"]
        calibrated=true_static(r['k']) if r['status']=='selected' else {'stable':False,'J':None,'status':r['status']}
        comparisons={}
        for arm in ['reset_h1','reset_h2','carry_h1']:
            ref=old[arm];stable_both=calibrated['stable'] and ref['stable']
            gap=calibrated['J']-ref['J'] if stable_both else None
            # Numerically indistinguishable differences are counted as ties.
            tol=1e-9*max(1.,abs(calibrated['J']),abs(ref['J'])) if stable_both else None
            comparisons[arm]={'both_stable':stable_both,'gap':gap,
                'calibration_wins':bool(stable_both and gap < -tol),
                'calibration_loses':bool(stable_both and gap > tol),
                'tie':bool(stable_both and abs(gap)<=tol),
                'calibration_stable_reference_unstable':bool(calibrated['stable'] and not ref['stable']),
                'calibration_unstable_reference_stable':bool(not calibrated['stable'] and ref['stable'])}
        outcomes.append({'index':r['index'],'rep':r['rep'],'B':r['B'],'k':r['k'],'alpha':r['alpha'],
             'selection_status':r['status'],'calibrated':calibrated,'comparators':old,'comparisons':comparisons,
             'joint_reset_win':comparisons['reset_h1']['calibration_wins'] and comparisons['reset_h2']['calibration_wins']})
    summaries=[]
    for budget in [64,256,1024,8192,65536]:
        rr=[r for r in outcomes if r['B']==budget]
        out={'B':budget,'n':len(rr),'selection_success':sum(r['selection_status']=='selected' for r in rr),
             'calibrated_stable':sum(r['calibrated']['stable'] for r in rr),
             'joint_reset_win':sum(r['joint_reset_win'] for r in rr),'arms':{},'comparisons':{}}
        for arm in ['calibrated','reset_h1','reset_h2','carry_h1']:
            ds=[r['calibrated'] if arm=='calibrated' else r['comparators'][arm] for r in rr]
            js=[d['J'] for d in ds if d['stable']]
            out['arms'][arm]={'stable':len(js),'unstable_or_unavailable':len(rr)-len(js),'median_cost_stable':float(np.median(js)) if js else None,
                'q10_cost_stable':float(np.quantile(js,.1)) if js else None,'q90_cost_stable':float(np.quantile(js,.9)) if js else None}
        for arm in ['reset_h1','reset_h2','carry_h1']:
            cc=[r['comparisons'][arm] for r in rr]
            dd={key:sum(c[key] for c in cc) for key in ['both_stable','calibration_wins','calibration_loses','tie','calibration_stable_reference_unstable','calibration_unstable_reference_stable']}
            gaps=[c['gap'] for c in cc if c['both_stable']]
            dd['median_gap_both_stable']=float(np.median(gaps)) if gaps else None
            reductions=[-r['comparisons'][arm]['gap']/r['comparators'][arm]['J'] for r in rr if r['comparisons'][arm]['both_stable']]
            dd['median_relative_reduction_both_stable']=float(np.median(reductions)) if reductions else None
            out['comparisons'][arm]=dd
        sr=[s for s in selected['rows'] if s['B']==budget and s['status']=='selected']
        out['gain_summary']={'median_k':float(np.median([r['k'] for r in sr])),
                             'median_alpha':float(np.median([r['alpha'] for r in sr]))}
        summaries.append(out)
    result={'selected_file_sha256':hashlib.sha256((ROOT/'results/selected_gains.json').read_bytes()).hexdigest(),
            'rows':outcomes,'summary':summaries,'inference':'Descriptive paired reuse of previously studied data; no finite-sample deployment guarantee.'}
    (ROOT/'results/evaluation.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    (ROOT/'results/summary.json').write_text(json.dumps(summaries,indent=2)+'\n')
    for s in summaries:
        print(json.dumps({'B':s['B'],'stable':s['calibrated_stable'],'joint_reset_win':s['joint_reset_win'],
            'wins':{a:s['comparisons'][a]['calibration_wins'] for a in s['comparisons']},
            'cost_medians':{a:s['arms'][a]['median_cost_stable'] for a in s['arms']}}))
if __name__=='__main__':main()
