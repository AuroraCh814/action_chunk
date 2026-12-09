"""Plot the exact-moment population comparisons at both endpoints.

Usage: python plot_endpoint_costs.py
Dependencies: Python 3.9+, matplotlib 3.6+.  No trajectory simulation or refitting.
Signed effect is the percent reduction delivered by the same prescribed chunk
relative to the indicated comparator, 100 * (J_ref - J_chunk) / J_ref.
"""
from pathlib import Path
from data_paths import result_path
import csv
import json
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D

HERE = Path(__file__).resolve().parent
SOURCE = result_path("population_results.json")
rows = sorted((r for r in json.loads(SOURCE.read_text()) if r["beta_exact"] == "1"), key=lambda r: r["e"])
assert [r["e_exact"] for r in rows] == ["0", "1/3"]
assert all(r["a"] == 2 / 3 and r["c"] == 10 and r["H"] == 10 for r in rows)
refs = ["J_original", "J_half", "J_static", "J_memory"]
for r in rows:
    assert 0 <= r["J_static_upper"] - r["J_static_lower"] < 1e-9
    assert all(r["stable_" + k] and not r["unresolved_" + k] for k in ("chunk", "original", "half", "memory"))
    r["J_static"] = (r["J_static_upper"] + r["J_static_lower"]) / 2
    r["effects"] = {k: 100 * (r[k] - r["J_chunk"]) / r[k] for k in refs}
assert rows[0]["effects"]["J_static"] < 0 < rows[1]["effects"]["J_static"]
assert rows[0]["effects"]["J_original"] > 0 and rows[1]["effects"]["J_original"] > 0
assert [round(r["effects"]["J_static"], 2) for r in rows] == [-4.10, 2.84]
assert all(r["effects"]["J_memory"] < 0 for r in rows)
with (HERE / "endpoint_costs.csv").open("w", newline="") as h:
    w = csv.writer(h); w.writerow(["e", "beta", "a", "c", "H", "comparator", "J_comparator",
          "J_chunk", "J_static_lower", "J_static_upper", "chunk_cost_reduction_percent"])
    for r in rows:
        for k in refs:
            w.writerow([r["e_exact"], 1, "2/3", 10, 10, k, r[k], r["J_chunk"], r["J_static_lower"], r["J_static_upper"], r["effects"][k]])

mpl.rcParams.update({"font.family":"DejaVu Sans", "mathtext.fontset":"dejavusans", "font.size":8.1,
    "axes.unicode_minus":True, "pdf.fonttype":42, "ps.fonttype":42, "svg.fonttype":"none",
    "text.color":"#243341", "axes.labelcolor":"#394A55", "axes.edgecolor":"#B8C2C8",
    "xtick.color":"#485861", "ytick.color":"#243341", "savefig.facecolor":"white"})
fig = plt.figure(figsize=(6.60, 3.18))
c0,c1 = "#536575", "#146B9F"
cols=[c0,c1]; glyphs=["o","D"]
# Two different comparison scales are identified in the x ticks, one per panel.
ax = fig.add_axes([.080,.225,.312,.495])
bx = fig.add_axes([.628,.225,.350,.495])
def base(a,xticks,xlim):
    for s in ["top", "right", "left"]: a.spines[s].set_visible(False)
    a.spines["bottom"].set_color("#A9B7BF")
    a.tick_params(axis="x",labelsize=7.2,length=3,width=.65,pad=4)
    a.tick_params(axis="y",length=0,pad=6,labelsize=7.9)
    a.set_xlim(*xlim); a.set_xticks(xticks)
    a.grid(axis="x", color="#E2E7EA", linewidth=.6)
    a.axvline(0, color="#71808B", linewidth=1.0, zorder=1)
    a.set_axisbelow(True)
def fmt(x):
    return ("+" if x>0 else "−") + f"{abs(x):.2f}"
def point(a,x,y,i,above=False,align="left",short_line=False):
    if short_line: a.plot([0,x],[y,y],color=cols[i], lw=1.55, alpha=.58, zorder=2, solid_capstyle="round")
    a.scatter(x,y,s=29 if i==0 else 26, marker=glyphs[i], facecolor="white" if i==0 else cols[i],
      edgecolor=cols[i], linewidth=1.25, zorder=3)
    if above:
        a.annotate(fmt(x),(x,y),xytext=(0,6),textcoords="offset points",ha="center",va="bottom",
          fontsize=8, color=cols[i], weight="semibold")
    else:
        a.annotate(fmt(x),(x,y),xytext=((5 if align=="left" else -5),0),textcoords="offset points",
          ha=align,va="center",fontsize=7.65,color=cols[i],weight="semibold")
base(ax,[0,20,40,60],(-1.4,65))
ax.set_ylim(-.74,1.76); ax.set_yticks([1,0],labels=[r"$e=0$",r"$e=1/3$"])
for i,r in enumerate(rows): point(ax,r["effects"]["J_original"],1-i,i,above=True,short_line=True)
base(bx,[-20,-10,0,5],(-23,12.4))
bx.set_ylim(-.76,2.73)
labels=["Half gain","Optimal static gain","Additional history"]
bx.set_yticks([2,1,0],labels=labels)
for tick in bx.get_yticklabels():
    if tick.get_text()=="Optimal static gain": tick.set_weight("semibold")
bx.axhspan(.57,1.43,facecolor="#EAF2F6",zorder=0)
for j,k in enumerate(refs[1:]):
    for i,r in enumerate(rows):
        x=r["effects"][k]; y=2-j+(0.17 if i==0 else -.17)
        point(bx,x,y,i,align="left" if x>0 or x < -12 else "right",short_line=False)
fig.text(.024,.915,"A",fontweight="bold",fontsize=11.0)
fig.text(.061,.915,"Original feedback",fontweight="bold",fontsize=9.7)
fig.text(.445,.915,"B",fontweight="bold",fontsize=11.0)
fig.text(.483,.915,"Alternative feedback laws",fontweight="bold",fontsize=9.7)
fig.text(.024,.835,"Benefit before recalibration",fontsize=8.0,color="#52636D")
fig.text(.445,.835,"Does the benefit survive?",fontsize=8.0,color="#52636D")
fig.text(.505,.078,"Cost reduction from executing two actions, relative to each comparator (%)",
         ha="center",fontsize=8.1)
legend_handles=[Line2D([0],[0],linestyle="None",marker=glyphs[i],markersize=5.4,color=cols[i],
   markerfacecolor="white" if i==0 else cols[i], markeredgewidth=1.15) for i in (0,1)]
bx.legend(legend_handles,[r"$e=0$",r"$e=1/3$"],loc="lower center", bbox_to_anchor=(.53,.99),
        ncol=2, frameon=False, handlelength=.85, handletextpad=.35, columnspacing=1.4,
        fontsize=7.3,borderaxespad=0)
for ext in ["pdf","svg","png"]:
    fig.savefig(HERE / ("endpoint_costs."+ext), dpi=250 if ext=="png" else 150,
                metadata={"Creator":"L4DC2027 figure generation"})
plt.close(fig)
