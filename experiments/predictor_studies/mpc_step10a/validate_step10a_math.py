"""Independent physical-model and continuous-box implementation checks."""
import json,sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'mpc_step9b'))
from step9b_directional import plants,build,raw_cov,full_blocks,cost
from step10a_selector import I,confidence_box,point_costs,leaf_enclosure,select

def main():
    rng=np.random.default_rng(2026102110);physical=[];enclosures=[];joint=[];examples=[]
    for case in plants()[:3]:
      A,B,W,V=case[1:];a=A[1,1];c=A[0,1];q=W[1,1];r=W[0,0]+V
      g0=c*c*(q+1)/(1-a*a)+r;g1=a*(g0-r)
      cov=raw_cov(A,B,W,V,[('u',0),('y',2),('y',3)])
      joint.append(float(np.max(abs(cov-np.array([[1,c,c*a],[c,g0,g1],[c*a,g1,g0]])))))
      for history in [1,2]:
        model=build(case,history,10);F=model['F']
        for j in range(16):
          aa=float(rng.uniform(.2,.85));cc=float(rng.uniform(.5,4));qq=float(rng.uniform(.2,2));rr=float(rng.uniform(.2,2));ff=F+rng.normal(size=F.shape)*.01
          gg0=cc*cc*(qq+1)/(1-aa*aa)+rr;gg1=aa*(gg0-rr)
          vv=point_costs(aa,cc,gg0,gg1,ff)
          caseA=np.array([[0.,cc],[0.,aa]]);caseB=np.array([0.,1.]);caseW=np.diag([rr/2,qq]);caseV=rr/2
          old=[cost(*full_blocks(caseA,caseB,caseW,caseV,ff,h)) for h in [1,2]]
          assert all(x['stable']==y['stable'] for x,y in zip(vv,old))
          for x,y in zip(vv,old):
            if x['stable']:physical.append(abs(x['J']-y['J'])/max(1,abs(y['J'])))
        for radius in [0.,1e-5,1e-4,1e-3]:
          theta=np.array([a,c,g0,g1]);width=radius*np.maximum(1,abs(theta));box=np.column_stack([theta-width,theta+width]);z=leaf_enclosure(box,F)
          if not z['gate']:continue
          for k in range(10):
            pp=rng.uniform(box[:,0],box[:,1]);v=point_costs(*pp,F)
            assert all(x['stable'] for x in v)
            gap=v[1]['J']-v[0]['J'];tol=1e-11*max(1,abs(gap))
            assert z['gap'][0]-tol<=gap<=z['gap'][1]+tol
            for h in range(2):assert z['costs'][h][0]-tol<=v[h]['J']<=z['costs'][h][1]+tol
            enclosures.append(dict(radius=radius,width=z['gap'][1]-z['gap'][0]))
        # Deterministic data-statistic inputs check the entire API; no claim
        # that expected scatter is a random training dataset.
        examples.append(dict(case=case[0],history=history,population_gap=model['gap'],selector=select(F,131072*cov,131072)))
    assert max(physical)<1e-10 and max(joint)<1e-12
    # Actual raw windows and sufficient-statistic calculations agree.
    X=rng.normal(size=(300,3))@np.linalg.cholesky(cov).T;S=X.T@X;cc=confidence_box(S,len(X))
    slope=np.linalg.lstsq(X[:,:1],X[:,1:],rcond=None)[0][0]
    assert np.max(abs(slope-S[0,1:]/S[0,0]))<1e-12
    report=dict(physical_comparisons=len(physical),maximum_relative_physical_error=max(physical),joint_covariance_error=max(joint),point_enclosures_checked=len(enclosures),api_examples=examples,raw_window_statistic_check=True)
    # For a=.5,c=2 and positive unit output feedback, the h=1 companion
    # matrix has the analytic unstable pole (.5+sqrt(.25+8))/2.
    ff=np.ones((10,1));tt=np.array([.5,2.,4*2/(1-.25)+1,.5*(4*2/(1-.25))]);bb=np.c_[tt-1e-5,tt+1e-5]
    vv=point_costs(*tt,ff);zz=leaf_enclosure(bb,ff)
    assert abs(vv[0]['rho']-(.5+np.sqrt(.25+8))/2)<1e-12 and not zz['gate']
    report.update(explicit_unstable_controller_rejected=True,unstable_test_rho_h1=vv[0]['rho'])
    (HERE/'step10a_math_validation.json').write_text(json.dumps(report,indent=2))
    print(json.dumps({k:v for k,v in report.items() if k!='api_examples'},indent=2))
    print('Population expected-scatter choices:',[(x['case'],x['history'],x['selector']['choice'],x['selector']['gap'] if 'gap' in x['selector'] else None) for x in examples])

if __name__=='__main__':main()
