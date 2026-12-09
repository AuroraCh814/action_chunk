"""Algebra and finite-error sanity checks; not new training experiments."""
from pathlib import Path
import hashlib,json
import numpy as np
from planner_bounds import (constants,realized_bounds,normalized_jacobian,
    normalized_remainder_radius,refined_normalized_constants,
    refined_normalized_remainder_radius,op)

HERE=Path(__file__).resolve().parent
rng=np.random.default_rng(12027)
rows=[]
for i in range(80):
    H,q=10,7
    G=rng.normal(size=(H,q+H))
    M=rng.normal(size=(q,q));W=M@M.T+.1*np.eye(q)
    c=constants(G,q,W)
    for e in (.001,.03,.3,1.):
        V=rng.normal(size=G.shape);V*=e/np.linalg.norm(V)
        dG=np.hstack((np.linalg.solve(c['W2'].T,V[:,:q].T).T,V[:,q:]))
        b=realized_bounds(G+dG,G,q,W,c)
        assert b['normal_identity_residual']<1e-11
        assert b['remainder_identity_residual']<1e-11
        assert b['exact_error']<=b['direction_bound']+1e-11
        assert b['exact_error']<=b['uniform_fro']['bound']+1e-11
        assert b['exact_error']<=b['global_spectral_bound']+1e-11
        assert b['exact_remainder']<=b['remainder_bound']+1e-11
        rows.append(dict(draw=i,epsilon=e,**b))

normalized=[]
for i in range(20):
    H,q=10,7
    G=rng.normal(size=(H,q+H))
    M=rng.normal(size=(q,q));W=M@M.T+.1*np.eye(q)
    L=np.linalg.cholesky(W)
    B=rng.normal(size=(H,H))+np.eye(H)
    c=constants(G,q,W,history_factor=L)
    J=normalized_jacobian(c,B)
    rc=refined_normalized_constants(c,B)
    for eps in (1e-4,1e-3,.01):
        T=rng.normal(size=G.shape);T*=eps/np.linalg.norm(T)
        Ebar=B@T
        dG=np.hstack((np.linalg.solve(L.T,Ebar[:,:q].T).T,Ebar[:,q:]))
        b=realized_bounds(G+dG,G,q,W,c)
        nr=normalized_remainder_radius(eps,c,B)
        rr=refined_normalized_remainder_radius(eps,c,B,rc)
        if nr is not None:
            assert b['exact_remainder']<=nr+1e-11
            assert rr<=nr+1e-11
        if rr is not None:
            assert b['exact_remainder']<=rr+1e-11
        assert abs(np.linalg.norm(J@T.ravel())-b['linear_error'])<1e-10
        normalized.append(dict(draw=i,epsilon=eps,exact_remainder=b['exact_remainder'],
            normalized_bound=nr,refined_bound=rr,
            derivative_error=abs(np.linalg.norm(J@T.ravel())-b['linear_error'])))
out=dict(seed=12027,description='Independent random matrices for algebraic sanity only; no statistical performance evidence.',
         ordinary_checks=len(rows),normalized_checks=len(normalized),rows=rows,normalized_rows=normalized,
         max_identity_error=max(r['normal_identity_residual'] for r in rows),
         max_remainder_identity_error=max(r['remainder_identity_residual'] for r in rows),
         source_sha256=hashlib.sha256((HERE/'planner_bounds.py').read_bytes()).hexdigest())
(HERE/'planner_checks.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k not in ('rows','normalized_rows')},indent=2))
