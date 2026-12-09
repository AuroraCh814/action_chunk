"""Bounded analytic checks for the scalar action-chunking gate.

No random search or fitted data. Fractions provide exact h=2 values.
"""
from fractions import Fraction as Fr
from math import sqrt


def scalar_cost(a, b, f, r, Q, R, h, W=Fr(1)):
    """Stationary phase-average moments for u[kh+j]=f*r**j*x[kh]."""
    m = [Fr(1)]
    noise = [Fr(0)]
    for j in range(h):
        m.append(a * m[-1] + b * f * r**j)
        noise.append(a*a * noise[-1] + W)
    if abs(m[h]) >= 1:
        return {"stable": False, "block": m[h]}
    boundary = noise[h] / (1 - m[h]**2)
    state = sum(m[j]**2 * boundary + noise[j] for j in range(h)) / h
    inp = f*f * boundary * sum(r**(2*j) for j in range(h)) / h
    return {"stable": True, "block": m[h], "state": state,
            "input": inp, "cost": Q*state + R*inp}


def oracle(a, b, Q, R):
    c = R*(1-a*a)-Q*b*b
    P = (-c + sqrt(c*c+4*b*b*Q*R))/(2*b*b)
    f = -b*P*a/(R+b*b*P)
    return P, f


if __name__ == "__main__":
    f, r, Q, R, b = -Fr(1,4), Fr(1,2), Fr(1,80), Fr(1), Fr(1)
    ah, bh, ph = Fr(7,4), Fr(5), Fr(1,10)
    assert f == -bh*ph*ah/(R+bh*bh*ph)
    assert r == ah+bh*f
    assert ph == Q+R*f*f+r*r*ph
    for a in [Fr(1), Fr(101,100)]:
        c1, c2 = [scalar_cost(a,b,f,r,Q,R,h) for h in (1,2)]
        q = a+b*f
        m = (a+r)*q-a*r
        dv = m*m+a*a-(1+a*a)*q*q
        du = (1+a*a)*(1+r*r)*(1-q*q)-2*(1-m*m)
        denom = 2*(1-m*m)*(1-q*q)
        assert c2["state"]-c1["state"] == (1+q*q)*dv/denom
        assert c2["input"]-c1["input"] == f*f*du/denom
        assert c2["cost"] < c1["cost"]
        assert c2["state"] > c1["state"]
        P, fs = oracle(float(a),1,float(Q),1)
        assert P < float(c2["cost"])
        half = scalar_cost(a,b,f/2,r,Q,R,1)
        assert half["cost"] < c2["cost"]
        print("a =",a,"nominal LQR gain =",f,"r =",r)
        for h,c in [(1,c1),(2,c2)]:
            print("h =",h,c)
        print("cost gap exact =",c2["cost"]-c1["cost"],
              "decimal =",float(c2["cost"]-c1["cost"]))
        print("oracle cost =",P,"oracle static gain =",fs)
        print("fixed half-gain one-step baseline =",half)
    # Exact checks of the all-h matched closed-loop formula.
    for a,q in [(Fr(1),Fr(1,2)),(Fr(6,5),Fr(1,2))]:
        for h in (2,3,5):
            z=scalar_cost(a,Fr(1),q-a,q,Fr(1),Fr(1),h)
            z1=scalar_cost(a,Fr(1),q-a,q,Fr(1),Fr(1),1)
            assert z["state"] > z1["state"]
            assert z["input"] >= z1["input"]
    print("All exact checks passed.")
