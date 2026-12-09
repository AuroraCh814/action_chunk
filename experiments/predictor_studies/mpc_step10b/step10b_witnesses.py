"""Fixed-data ambiguity witnesses; searches propose points, intervals verify them.

No true plant, true costs, population gains, or replay outcome enters the search.
The original five-pivot set C is distinguished from its rectangular cover B.
"""
from __future__ import annotations
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import sys,json,time,hashlib,itertools,concurrent.futures as cf
from pathlib import Path
import numpy as np
from scipy.stats import chi2
from scipy.optimize import minimize
HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'mpc_step10a'
if not BASE.exists():BASE=HERE.parent/'baseline'/'mpc_step10a'
sys.path.insert(0,str(BASE))
from step10a_selector import I,down,up,confidence_box,leaf_enclosure,point_costs

GRID=17
INWARD=1e-6
MAXFEV=240

def original_pivots(S,n,delta=.05):
    conf=confidence_box(S,n,delta)
    def variance(v):
        ss=float(v@S@v)
        return [float(down(ss/chi2.ppf(1-delta/12,n))),float(up(ss/chi2.ppf(delta/12,n)))]
    return dict(confidence=conf,plus=variance(np.array([0.,1.,1.])),minus=variance(np.array([0.,1.,-1.])))

def unit_gap(a,c,F):
    # Independent ordinary 2-state implementation. Used only to propose points.
    A=np.array([[a,0.],[1.,0.]])
    B=np.array([[c],[0.]])
    out=[];rhos=[]
    for h in (1,2):
        M=np.eye(2);Ns=[np.zeros((2,2)),np.zeros((2,2))];Q=np.zeros((2,2));ks=np.zeros(2)
        for j in range(h):
            K=np.array([[0.,F[j,0]]]);D=M[1,:]
            Q+=np.outer(D,D)+K.T@K
            ks+=np.array([N[1,1] for N in Ns])
            M=A@M+B@K
            Ns=[A@Ns[0]@A.T+np.diag([1.,0.]),A@Ns[1]@A.T+np.diag([0.,1.])]
        rho=float(np.max(np.abs(np.linalg.eigvals(M))));rhos.append(rho)
        if rho>=1:return None
        T=np.eye(4)-np.kron(M,M)
        X=np.linalg.solve(T,np.column_stack([N.ravel() for N in Ns]))
        out.append(np.array([np.sum(Q/h*X[:,k].reshape(2,2).T)+ks[k]/h for k in (0,1)]))
    return out[1]-out[0],rhos,out

def polygon_clip(poly,v,b):
    if not len(poly):return poly
    out=[]
    for i,x in enumerate(poly):
        y=poly[(i+1)%len(poly)];sx=b-v@x;sy=b-v@y
        if sx>=0:out.append(x)
        if (sx>=0)!=(sy>=0):out.append(x+(y-x)*sx/(sx-sy))
    return np.asarray(out)

def polygon(a,c,piv,kind):
    box=np.asarray(piv['confidence']['box']);g0,g1=box[2],box[3]
    lo=np.array([g0[0],g1[0]]);hi=np.array([g0[1],g1[1]])
    # Interior margins keep verification independent of optimizer tolerances.
    lo=lo+INWARD*(hi-lo);hi=hi-INWARD*(hi-lo)
    poly=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])
    constraints=[]
    scale=max(1.,abs(box[2]).max(),abs(box[3]).max(),c*c)
    eps=1e-9*scale
    constraints.extend([(np.array([0.,-(1/a-a)]),-c*c-eps),(np.array([-1.,1/a]),-eps)])
    if kind=='C':
        for v,interval in [(np.array([2.,2.]),piv['plus']),(np.array([2.,-2.]),piv['minus'])]:
            width=interval[1]-interval[0]
            constraints.extend([(v,interval[1]-INWARD*width),(-v,-interval[0]-INWARD*width)])
    for v,b in constraints:
        poly=polygon_clip(poly,v,b)
        if not len(poly):break
    return poly

def ac_from_unit(t,piv,kind):
    box=np.asarray(piv['confidence']['box']);base=np.asarray(piv['confidence']['base'])
    if kind=='C':
        c=base[0,0]+t[0]*(base[0,1]-base[0,0]);d=base[1,0]+t[1]*(base[1,1]-base[1,0]);a=d/c
    else:
        a=box[0,0]+t[0]*(box[0,1]-box[0,0]);c=box[1,0]+t[1]*(box[1,1]-box[1,0])
    return float(a),float(c)

def search_region(F,piv,kind):
    proposed=[];calls=0
    def evaluate(t,sgn):
        nonlocal calls
        calls+=1
        a,c=ac_from_unit(t,piv,kind)
        if not 0<a<1 or c<=0:return 1e50,None
        u=unit_gap(a,c,F)
        if u is None:return 1e50,None
        poly=polygon(a,c,piv,kind)
        if not len(poly):return 1e50,None
        ds,dr=u[0];coef=np.array([dr,((1-a*a)*ds-dr)/a]);values=poly@coef-ds*c*c
        k=int(np.argmin(sgn*values))
        return float(sgn*values[k]),dict(theta=[a,c,*map(float,poly[k])],gap=float(values[k]),unit_t=list(map(float,t)))
    for t in itertools.product(np.linspace(INWARD,1-INWARD,GRID),repeat=2):
        for s in (-1,1):
            value,p=evaluate(t,s)
            if p is not None:proposed.append(p)
    if not proposed:return dict(proposals=[],evaluations=calls)
    initial=sorted(proposed,key=lambda p:p['gap'])
    for s,start in [(1,initial[0]),(-1,initial[-1])]:
        def obj(t):return evaluate(t,s)[0]
        res=minimize(obj,start['unit_t'],method='Powell',bounds=[(INWARD,1-INWARD)]*2,options={'maxfev':MAXFEV,'maxiter':30,'xtol':1e-7,'ftol':1e-9})
        _,p=evaluate(res.x,s)
        if p is not None:proposed.append(p)
    # Verify a bounded number of extreme candidates, not optimizer success.
    ordered=sorted(proposed,key=lambda p:p['gap'])
    candidates=ordered[:4]+ordered[-4:]
    checked=[verify_point(p['theta'],F,piv,kind) for p in candidates]
    valid=[p for p in checked if p['verified']]
    negative=[p for p in valid if p['gap_interval'][1]<0]
    positive=[p for p in valid if p['gap_interval'][0]>0]
    return dict(evaluations=calls,negative=min(negative,key=lambda p:p['gap_interval'][1]) if negative else None,
                positive=max(positive,key=lambda p:p['gap_interval'][0]) if positive else None,
                exploratory_min=ordered[0]['gap'],exploratory_max=ordered[-1]['gap'],
                attempted_verifications=len(checked),verification_failures=[p for p in checked if not p['verified']],
                opposite_verified=bool(negative and positive))

def verify_point(theta,F,piv,kind):
    a,c,g0,g1=[I(v) for v in theta];box=np.asarray(piv['confidence']['box']);base=np.asarray(piv['confidence']['base'])
    membership=[]
    def inside(name,val,interval):
        lower=float(down(val.lo-interval[0]));upper=float(down(interval[1]-val.hi))
        membership.append(dict(name=name,lower_slack=lower,upper_slack=upper,inside=lower>0 and upper>0))
    for name,val,interval in zip(['a_box','c_box','gamma0_box','gamma1_box'],[a,c,g0,g1],box):inside(name,val,interval)
    if kind=='C':
        inside('c_pivot',c,base[0]);inside('ca_pivot',c*a,base[1]);inside('gamma0_pivot',g0,base[2]);inside('plus_pivot',2*(g0+g1),piv['plus']);inside('minus_pivot',2*(g0-g1),piv['minus'])
    sigma=g1*(I(1.)/a-a)-c*c;r=g0-g1/a
    physical=bool(a.lo>0 and a.hi<1 and c.lo>0 and sigma.lo>0 and r.lo>0)
    out=dict(theta=list(map(float,theta)),region=kind,membership=membership,physical=physical,sigma_interval=sigma.bounds(),observation_noise_interval=r.bounds(),verified=False)
    if not physical or not all(x['inside'] for x in membership):return out
    v=leaf_enclosure([[float(x),float(x)] for x in theta],F)
    out['enclosure']=v;out['gap_interval']=v.get('gap')
    out['verified']=bool(v.get('gate') and not v.get('empty') and v.get('gap') and (v['gap'][1]<0 or v['gap'][0]>0))
    return out

def job(item):
    fit_index,case,rep,F,S=item;started=time.monotonic();piv=original_pivots(S,131072)
    out=dict(fit_index=fit_index,case=case,rep=rep,F_sha256=hashlib.sha256(F.tobytes()).hexdigest(),S_sha256=hashlib.sha256(S.tobytes()).hexdigest(),pivots=piv)
    if not piv['confidence']['available']:
        out.update(classification='confidence_unavailable',seconds=time.monotonic()-started);return out
    C=search_region(F,piv,'C');out['C']=C
    if C.get('opposite_verified'):
        B=dict(negative=verify_point(C['negative']['theta'],F,piv,'B'),positive=verify_point(C['positive']['theta'],F,piv,'B'),reused_from_C=True)
        B['opposite_verified']=bool(B['negative']['verified'] and B['positive']['verified']);out['B']=B
        out['classification']='original_pivot_set_ambiguous'
    else:
        B=search_region(F,piv,'B');out['B']=B
        out['classification']='rectangle_ambiguous_only' if B.get('opposite_verified') else 'no_opposite_witness_found'
    out['seconds']=time.monotonic()-started
    return out

def load_jobs():
    raw=json.loads((BASE/'step10a_raw.json').read_text());z=np.load(BASE/'step10a_sufficient_statistics.npz');records={r['fit_index']:r for r in raw['records'] if r['N_id']==131072}
    jobs=[]
    for i,f in enumerate(raw['fits']):
        if f['history']==1 and f['N_fit']==8192:
            r=records[i];jobs.append((i,f['case'],f['rep'],z['F'][i,:,:1].copy(),z['identification_scatter'][r['identification_scatter_index']].copy()))
    assert len(jobs)==300
    return jobs

def check_cost_implementation(jobs):
    checks=[]
    for item in jobs[::50]:
        F,S=item[3:];piv=original_pivots(S,131072);a,c=ac_from_unit([.5,.5],piv,'C');poly=polygon(a,c,piv,'C')
        if len(poly):
            g0,g1=np.mean(poly,axis=0);u=unit_gap(a,c,F);old=point_costs(a,c,g0,g1,F);sigma=g1*(1/a-a)-c*c;r=g0-g1/a
            fast=[float(np.array([sigma,r])@v) for v in u[2]]
            err=max(abs(fast[k]-old[k]['J']) for k in (0,1));assert err<1e-10;checks.append(err)
    return dict(cases=len(checks),maximum_absolute_error=max(checks))

def main():
    jobs=load_jobs();started=time.monotonic()
    protocol=dict(step='10B',task='Opposite-sign point witnesses for fixed confidence sets',cohort='All 300 observation-only fits, N_fit=8192, N_id=131072, cases beneficial/harmful/near_tie, 100 saved replications each',
      scopes={'C':'Original five-pivot set, preserving ca and both variance-sum/difference constraints, intersected with positive physical parameters','B':'Original rectangular outer cover intersected with positive physical parameters'},
      search=dict(grid_per_axis=GRID,grid_parameterization_C='c and ca',grid_parameterization_B='a and c',noise_moments='Affine objective on clipped 2D feasible polygon',inward_fraction=INWARD,local_refinement='Powell from grid minimum and maximum',maxfev_per_direction=MAXFEV,maxiter=30,workers=3),
      verification='Existing outward-rounded interval operations prove strict membership, positive noise, Schur stability, and gap sign at each returned point; numerical quantile evaluation follows Step10A and is not a formal special-function proof',
      interpretation='Opposite verified points establish ambiguity of that represented set only. Failure to find them proves nothing about uniform sign or statistical sufficiency. Optima are exploratory, not global range bounds.',
      true_plant_access=False,source_hashes={n:hashlib.sha256((BASE/n).read_bytes()).hexdigest() for n in ['step10a_raw.json','step10a_sufficient_statistics.npz','step10a_selector.py']})
    (HERE/'witness_protocol.json').write_text(json.dumps(protocol,indent=2))
    if '--check' in sys.argv:
        print(json.dumps(check_cost_implementation(jobs)));return
    results=[]
    with (HERE/'witness_results.jsonl').open('w') as output,cf.ProcessPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(job,item) for item in jobs]
        for future in cf.as_completed(futures):
            result=future.result();results.append(result);output.write(json.dumps(result)+'\n');output.flush()
            if len(results)%10==0:print('witnesses',len(results),'elapsed',round(time.monotonic()-started,1),flush=True)
    summary=dict(total=len(results),seconds=time.monotonic()-started,counts={},by_case={})
    for x in results:summary['counts'][x['classification']]=summary['counts'].get(x['classification'],0)+1
    for case in ['beneficial','harmful','near_tie']:
        rows=[x for x in results if x['case']==case];counts={}
        for x in rows:counts[x['classification']]=counts.get(x['classification'],0)+1
        summary['by_case'][case]=dict(counts=counts,seconds_median=float(np.median([x['seconds'] for x in rows])))
    slacks=[];margins=[];failures=0
    for row in results:
        for region in ['C','B']:
            v=row[region];failures+=len(v.get('verification_failures',[]))
            for side in ['negative','positive']:
                w=v.get(side)
                if w:
                    slacks.extend(min(s['lower_slack'],s['upper_slack']) for s in w['membership'])
                    g=w['gap_interval'];margins.append(-g[1] if g[1]<0 else g[0])
    summary.update(attempted_extreme_verification_failures=failures,minimum_verified_membership_slack=min(slacks),minimum_verified_sign_margin=min(margins),independent_search_cost_check=check_cost_implementation(jobs))
    summary['interpretation']='Only original_pivot_set_ambiguous establishes opposite feasible stable signs in the original five-pivot confidence set. rectangle_ambiguous_only does not prove the original set has a uniform preference. no_opposite_witness_found is unresolved, never a uniform-sign certificate.'
    (HERE/'witness_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
