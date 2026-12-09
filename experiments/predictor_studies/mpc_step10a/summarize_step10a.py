"""Summarize fixed-protocol results and audit saved sufficient statistics."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step9b'))
from step9b_directional import plants,planner

def main():
    raw=json.loads((HERE/'step10a_raw.json').read_text());fits=raw['fits'];records=raw['records'];npz=np.load(HERE/'step10a_sufficient_statistics.npz')
    cs={x[0]:x for x in plants()[:3]};groups={};confunique={};maxfit=0.;maxplan=0.
    for i,f in enumerate(fits):
        q=f['history'];ix=[0]+list(range(2,12)) if q==1 else list(range(12));S=npz['fit_scatter'][f['fit_scatter_index']]
        G=np.linalg.solve(S[np.ix_(ix,ix)],S[12:,ix].T).T;F=planner(G,q)
        maxfit=max(maxfit,float(np.max(abs(G-npz['G'][i,:,:10+q]))));maxplan=max(maxplan,float(np.max(abs(F-npz['F'][i,:,:q]))))
    for rec in records:
        f=fits[rec['fit_index']];ans=rec['selector'];n=rec['N_id'];key=(f['case'],f['history'],f['N_fit'],n)
        groups.setdefault(key,[]).append(rec)
        _,A,B,W,V=cs[f['case']];a=A[1,1];c=A[0,1];g0=c*c*(W[1,1]+1)/(1-a*a)+W[0,0]+V;g1=a*(g0-W[0,0]-V)
        base=ans['confidence'].get('base');truth=np.array([c,c*a,g0,g1]);basecovered=bool(base is not None and np.all(truth>=np.array(base)[:,0]) and np.all(truth<=np.array(base)[:,1]))
        confunique[(f['case'],f['rep'],n)]=basecovered
        rec['base_confidence_contains_truth']=basecovered
        # The earlier field tests the derived rectangle only when available.
        rec['box_contains_truth']=rec.pop('confidence_contains_truth',rec.get('box_contains_truth'))
        if not ans['gate']:ans['gap']=None
    # Canonical JSON uses null for unavailable intervals, not Infinity tokens.
    (HERE/'step10a_raw.json').write_text(json.dumps(raw,allow_nan=False))
    def counts(rows):
        return dict(comparisons=len(rows),gate=sum(r['selector']['gate'] for r in rows),certified=sum(bool(r['selector']['choice']) for r in rows),
                    choose_h1=sum(r['selector']['choice']==1 for r in rows),choose_h2=sum(r['selector']['choice']==2 for r in rows),
                    wrong=sum(r['wrong_certificate'] for r in rows),interval_misses=sum(r['selector']['gate'] and not r['gap_covered'] for r in rows),
                    point_decisions=sum(bool(r['point_choice']) for r in rows),point_wrong=sum(r['wrong_point_choice'] for r in rows),
                    reversals=sum(r['learned_population_reversal'] for r in rows),certified_reversals=sum(r['certified_reversal'] for r in rows))
    summary=dict(protocol=raw['protocol'],independent_replications=300,learned_pairs=len(fits),selection_comparisons=len(records),
        unstable_pairs=sum(not f['stable'] for f in fits),max_saved_fit_error=maxfit,max_saved_plan_error=maxplan,
        pooled={str(n):counts([r for r in records if r['N_id']==n]) for n in raw['protocol']['identification_sizes']},
        confidence={str(n):dict(count=sum(k[2]==n for k in confunique),covered=sum(v for k,v in confunique.items() if k[2]==n)) for n in raw['protocol']['identification_sizes']},
        groups=[dict(case=k[0],history=k[1],N_fit=k[2],N_id=k[3],**counts(v)) for k,v in sorted(groups.items())])
    for group in summary['groups']:
        ff=[f for f in fits if f['case']==group['case'] and f['history']==group['history'] and f['N_fit']==group['N_fit']]
        stable=[f for f in ff if f['stable']]
        group.update(mean_J1=float(np.mean([f['costs'][0]['J'] for f in stable])),mean_J2=float(np.mean([f['costs'][1]['J'] for f in stable])),
                     true_h2_wins=sum(f['gap']<0 for f in stable),population_gap=ff[0]['population_gap'])
    # On the covered event, a wrong certificate or interval is a deterministic
    # enclosure bug, independently of the statistical failure allowance.
    deterministic_failures=[i for i,r in enumerate(records) if r['base_confidence_contains_truth'] and (r['wrong_certificate'] or (r['selector']['gate'] and not r['gap_covered']))]
    summary['covered_event_enclosure_failures']=deterministic_failures
    assert not deterministic_failures and maxfit<1e-12 and maxplan<1e-12
    assert len(fits)==1200 and len(records)==3600 and len(confunique)==900
    (HERE/'step10a_validation_summary.json').write_text(json.dumps(summary,indent=2))
    print(json.dumps({k:v for k,v in summary.items() if k not in ['groups','protocol']},indent=2))
    print('N_fit=8192,N_id=131072:',[(g['case'],g['history'],g['certified'],g['wrong'],g['choose_h2']) for g in summary['groups'] if g['N_fit']==8192 and g['N_id']==131072])

if __name__=='__main__':main()
