"""Exact covariance figures for the predeclared zero-error scalar reference."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(__file__).resolve().parent / 'outputs'
data=json.loads((OUT/"core_results.json").read_text())
ref=data["selected"]["fixed_zero_error_scalar"]
A=np.array([[1.2]])
B=np.array([[1.]])
W=np.eye(1)
F=np.array(ref[0]["nominal_gain"])
Rhat=A+B@F


def transient(h,T=40):
    Ls=[np.eye(1)]
    Ss=[np.zeros((1,1))]
    for j in range(h):
        K=F@np.linalg.matrix_power(Rhat,j)
        Ls.append(A@Ls[-1]+B@K)
        Ss.append(A@Ss[-1]@A.T+W)
    Pboundary=np.zeros((1,1))
    energies=[]
    for t in range(T+1):
        if t>0 and t%h==0:
            Pboundary=Ls[h]@Pboundary@Ls[h].T+Ss[h]
        j=t%h
        energies.append(float(np.trace(Ls[j]@Pboundary@Ls[j].T+Ss[j])))
    return energies


plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "savefig.bbox":"tight","font.family":"DejaVu Sans"})
fig,axes=plt.subplots(1,2,figsize=(10.1,3.65),layout="constrained")
colors={1:"#2455A4",2:"#D98518",4:"#A33D66"}
trans={}
for h in [1,2,4]:
    trans[str(h)]=transient(h)
    axes[0].plot(range(41),trans[str(h)],label=f"h = {h}",color=colors[h],lw=1.8)
axes[0].set(xlabel="Physical time t",ylabel=r"Expected state energy $\mathbb{E}\|x_t\|^2$",
            title="Exact expected trajectories, x₀ = 0",xlim=(0,40),ylim=(0,None))
axes[0].legend(frameon=False,loc="lower right",ncol=3)
axes[0].grid(alpha=.18)
hs=[r["h"] for r in ref]
axes[1].plot(hs,[r["J"] for r in ref],"o-",color="#2455A4",lw=1.8,label="Quadratic cost Jₕ")
axes[1].plot(hs,[r["state_energy"] for r in ref],"s--",color="#D98518",lw=1.8,label="State energy")
axes[1].set(xlabel="Execution horizon h",ylabel="Stationary average per physical step",
            title="Stationary performance",xticks=hs,ylim=(0,None))
axes[1].legend(frameon=False)
axes[1].grid(alpha=.18)
fig.suptitle("Exact-model reference: a = 1.2, b = 1, Q = R = W = 1",fontsize=12)
fig.savefig(OUT/"exact_model_curves.png",dpi=190)
fig.savefig(OUT/"exact_model_curves.pdf")
(OUT/"exact_model_transients.json").write_text(json.dumps({"time":list(range(41)),"expected_state_energy":trans,
  "caption":"Exact covariance calculations, not Monte Carlo samples. The repeated phases create the visible ripple. All horizons are stable; the stationary right panel averages across phases."},indent=2))
print("Saved exact_model_curves.png, exact_model_curves.pdf, exact_model_transients.json")
