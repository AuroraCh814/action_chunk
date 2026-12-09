"""Post-protocol diagnostic on one fixed saved fit; primary counts unchanged."""
import json,time
from pathlib import Path
import numpy as np
from step10a_selector import select,point_costs
HERE=Path(__file__).resolve().parent

def main():
    raw=json.loads((HERE/'step10a_raw.json').read_text());fits=raw['fits'];npz=np.load(HERE/'step10a_sufficient_statistics.npz')
    i=next(i for i,f in enumerate(fits) if f['case']=='beneficial' and f['history']==1 and f['N_fit']==8192 and f['rep']==0)
    r=next(r for r in raw['records'] if r['fit_index']==i and r['N_id']==131072);F=npz['F'][i,:,:1];S=npz['identification_scatter'][r['identification_scatter_index']]
    vals=[]
    for budget in [16,64,256]:
        started=time.monotonic();z=select(F,S,131072,max_leaves=budget)
        vals.append(dict(budget=budget,choice=z['choice'],gap=z['gap'],gate=z['gate'],seconds=time.monotonic()-started))
    box=np.array(r['selector']['confidence']['box']);base=np.array(r['selector']['confidence']['base']);points=[]
    for a in np.linspace(*box[0],7):
      for c in np.linspace(*box[1],7):
        if not base[1,0]<=a*c<=base[1,1]:continue
        for g0 in np.linspace(*box[2],3):
          for g1 in np.linspace(*box[3],3):
            if g1*(1/a-a)-c*c<=0 or g0-g1/a<=0:continue
            v=point_costs(a,c,g0,g1,F)
            if all(x['stable'] for x in v):points.append(dict(theta=[a,c,g0,g1],gap=v[1]['J']-v[0]['J']))
    res=dict(provenance='Post-protocol diagnostic, fixed first beneficial observation-only fit at N_fit=8192 and N_id=131072. Does not alter primary results.',fit_index=i,true_gap=fits[i]['gap'],enclosures=vals,feasible_point_count=len(points),minimum_point=min(points,key=lambda x:x['gap']),maximum_point=max(points,key=lambda x:x['gap']),point_grid_is_not_a_certificate=True)
    (HERE/'step10a_conservatism_diagnostic.json').write_text(json.dumps(res,indent=2))
    print(json.dumps(res,indent=2))

if __name__=='__main__':main()
