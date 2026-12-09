"""Finite-error first-action planner bound retaining projected error geometry.

This module receives the unchanged Step 12B planner constants.  Predictor
errors are Ebar=[(Zhat-Z)L,Uhat-U]=B T, where B is the chosen residual
covariance factor and T is the normalized full predictor fitting error.
All linear maps below act on row-major vec(T); no block is frozen.
"""
import numpy as np


def op(M):
    """Euclidean operator norm, including vector outputs."""
    M=np.asarray(M)
    return float(np.linalg.norm(M,2))


def _symvec(M):
    """Isometric upper-triangle representation of a real symmetric matrix."""
    n=len(M)
    return np.array([M[i,j]*(1. if i==j else np.sqrt(2.))
                     for i in range(n) for j in range(i,n)])


def projected_quantities(T,c,B):
    """Exact linear projections of normalized fitting error T."""
    q=c['Fb'].shape[1]
    E=np.asarray(B)@np.asarray(T)
    Db,Eu=E[:,:q],E[:,q:]
    Ai2=c['Ai2'];v=Ai2[:,0];Ub=c['U']@Ai2
    Dt=Eu@Ai2
    Q=Db+Eu@c['Fb']
    X=Ai2@(Eu.T@c['Rb']+c['U'].T@Q)
    Slin=Ub.T@Dt+Dt.T@Ub
    return dict(b=Dt,q=Q,x=X,s=Slin,l=Slin@v,a=Dt@v,
                linear=-v@X,Eu=Eu,Db=Db,v=v)


def row_geometry(c,B):
    """Return fixed linear maps needed for simultaneous score concentration.

    maps[name] @ vec(T) is the vectorized projection. Matrix outputs use
    row-major vec except s, whose symmetric upper triangle is isometric.
    Bounding every mapped output in Euclidean norm bounds its matrix
    operator norm. Removing zero output directions or using any fixed
    orthogonal output basis preserves this norm exactly.
    """
    B=np.asarray(B);H=B.shape[0];q=c['Fb'].shape[1];dim=H*(q+H)
    names=('b','q','x','s','l','a','linear')
    vectorize=lambda name,V:_symvec(V) if name=='s' else V.ravel()
    zero=projected_quantities(np.zeros((H,q+H)),c,B)
    maps={name:np.zeros((len(vectorize(name,zero[name])),dim)) for name in names}
    for j in range(dim):
        T=np.zeros((H,q+H));T.flat[j]=1.
        values=projected_quantities(T,c,B)
        for name in names:maps[name][:,j]=vectorize(name,values[name])
    return dict(maps=maps,map_norms={k:op(J) for k,J in maps.items()},
                shapes={k:list(zero[k].shape) for k in names},
                A_norm=op(c['A']),input_shape=(H,q+H),
                symmetric_output='s',output_vectorization='row major except symmetric s')


def inverse_bound(b,s,A_norm):
    """Global and local upper bounds for ||(I+S)^-1||.

    S=Slinear+Dt.T Dt. The positive quadratic term never worsens the
    lower bound using Slinear. A separate augmented-isometry argument
    gives (1-b)^-2. The ridge objective gives global fallback ||A||.
    """
    if min(b,s,A_norm)<0:raise ValueError('Norm upper bounds must be nonnegative.')
    candidates={'ridge_global':float(A_norm)}
    if s<1:candidates['linear_gram']=1/(1-s)
    if b<1:candidates['augmented_singular_value']=1/(1-b)**2
    which=min(candidates,key=candidates.get)
    return dict(bound=candidates[which],source=which,candidates=candidates)


def row_bound(norms,A_norm):
    """Finite bound from simultaneous upper bounds on seven projections.

    The resulting total bounds ||(fhat-f)L||. Every argument may be an
    exact projection norm or a proved simultaneous upper bound. Failure
    to beat an external admissible radius is inconclusive.
    """
    if isinstance(A_norm,dict):A_norm=A_norm['A_norm']
    b,q,x,s,l,a,linear=(float(norms[k]) for k in ('b','q','x','s','l','a','linear'))
    if min(b,q,x,s,l,a,linear)<0:raise ValueError('Norm upper bounds must be nonnegative.')
    inv=inverse_bound(b,s,A_norm)
    direct_quadratic=a*q
    row_gram=l+b*a
    corrected_rhs=x+b*q
    resolvent_correction=row_gram*inv['bound']*corrected_rhs
    remainder=direct_quadratic+resolvent_correction
    return dict(bound=linear+remainder,linear_bound=linear,mu=inv['bound'],remainder=remainder,
                remainder_bound=remainder,direct_quadratic=direct_quadratic,
                resolvent_correction=resolvent_correction,
                row_gram_bound=row_gram,rhs_bound=corrected_rhs,
                inverse=inv,projection_bounds={k:float(norms[k]) for k in norms})


def realized(T,c,B,matrix_norm='op'):
    """Numerical audit of exact row identity and realized projection bound."""
    v=projected_quantities(T,c,B)
    norm=lambda X:float(np.linalg.norm(X,'fro')) if matrix_norm=='fro' and X.ndim==2 else op(X)
    norms={k:norm(v[k]) for k in ('b','q','x','s','l','a','linear')}
    result=row_bound(norms,op(c['A']))
    S=v['s']+v['b'].T@v['b'];M=np.eye(len(S))+S
    Y=v['b'].T@v['q']
    error=-v['v']@np.linalg.solve(M,v['x']+Y)
    linear=v['linear'];remainder=error-linear
    row_identity=v['v']@S@np.linalg.solve(M,v['x']+Y)-v['v']@Y
    Uh=c['U']+v['Eu'];Zh=c['Z']+np.linalg.solve(c['W2'].T,v['Db'].T).T
    Fh=-np.linalg.solve(np.eye(Uh.shape[1])+Uh.T@Uh,Uh.T@Zh)
    direct=(Fh@c['W2']-c['Fb'])[0]
    result.update(exact_error=op(error),exact_remainder=op(remainder),
                  exact_inverse_norm=op(np.linalg.inv(M)),
                  exact_row_gram_norm=op(S@v['v']),
                  exact_linear=op(linear),
                  identity_residual=float(np.max(abs(row_identity-remainder))),
                  direct_planner_residual=float(np.max(abs(direct-error))),
                  bound_slack=result['bound']-op(error),
                  remainder_slack=result['remainder_bound']-op(remainder))
    return result
