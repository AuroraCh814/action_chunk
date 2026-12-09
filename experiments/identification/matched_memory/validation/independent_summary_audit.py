"""Independently check all60 analysis cells against merged scientific records."""
from pathlib import Path
from collections import defaultdict
import json,hashlib,numpy as np
from scipy.stats import binomtest
R=Path(__file__).resolve().parents[1]
rows=[json.loads(l) for l in (R/'experiment/learned_performance.jsonl').read_text().splitlines()]
summary=json.loads((R/'analysis/summary.json').read_text())
assert summary['source_sha256']==hashlib.sha256((R/'experiment/learned_performance.jsonl').read_bytes()).hexdigest()
groups=defaultdict(list)
for row in rows:groups[(row['plant'],row['B'])].append(row)
assert len(groups)==60
max_stat=0.;max_interval=0.;joint_by_budget=defaultdict(int);reversal_by_budget=defaultdict(int)
def stable(e):return e['stable'] and e['status']=='stable'
def win(a,b):return stable(a) and stable(b) and (a['J']-b['J']) < -1e-9*max(1.,a['J'],b['J'])
def check_stats(v,s):
 global max_stat
 assert s['n']==len(v)
 if not len(v):return
 expected=dict(mean=np.mean(v),median=np.median(v),q10=np.quantile(v,.1),q90=np.quantile(v,.9),minimum=min(v),maximum=max(v))
 for k,x in expected.items():
  err=abs(s[k]-x)/max(1.,abs(x));max_stat=max(max_stat,float(err));assert err<1e-12
for cell in summary['cells']:
 rr=groups[(cell['plant'],cell['B'])];assert len(rr)==200
 for arm,st in cell['arms'].items():
  values=[r['controllers'][arm] for r in rr]
  for key,n in st['status_counts'].items():assert n==sum(e['status']==key for e in values)
  check_stats([e['J'] for e in values if stable(e)],st['stable_only_cost'])
 for name,pair in cell['pairs'].items():
  a,b=pair['first'],pair['second'];values=[(r['controllers'][a],r['controllers'][b]) for r in rr]
  elig=[(x,y) for x,y in values if stable(x) and stable(y)]
  assert pair['both_stable']==len(elig)
  assert pair['first_strictly_better']==sum(win(x,y) for x,y in values)
  assert pair['second_strictly_better']==sum(win(y,x) for x,y in values)
  assert pair['stable_first_nondeployable_second']==sum(stable(x) and not stable(y) for x,y in values)
  assert pair['stable_second_nondeployable_first']==sum(stable(y) and not stable(x) for x,y in values)
  check_stats([x['J']-y['J'] for x,y in elig],pair['signed_first_minus_second'])
  check_stats([100*(y['J']-x['J'])/y['J'] for x,y in elig],pair['first_relative_improvement_percent'])
 joint=deploy=reversal=allfour=0;interactions=[]
 for row in rr:
  e=row['controllers'];r1,r2,c1,c2=[e[k] for k in ('reset_h1','reset_h2','carry_h1','carry_h2')]
  joint+=win(r2,r1) and win(r2,c1)
  deploy+=stable(r2) and (not stable(r1) or win(r2,r1)) and (not stable(c1) or win(r2,c1))
  reversal+=win(r2,r1) and win(c1,c2) and win(c1,r2)
  if all(stable(e) for e in (r1,r2,c1,c2)):
   allfour+=1;interactions.append((c2['J']-c1['J'])-(r2['J']-r1['J']))
 ev=cell['events']
 assert ev['primary_joint_chunk_win']==joint
 assert ev['deployment_joint_chunk_win']==deploy
 assert ev['reset_chunk_carry_replan_reversal']==reversal
 assert ev['all_four_stable']==allfour
 check_stats(interactions,ev['interaction_carry_gap_minus_reset_gap'])
 ci=binomtest(joint,200).proportion_ci(confidence_level=1-.05/60,method='exact')
 error=max(abs(ci.low-ev['primary_joint_CP95_simultaneous_60'][0]),abs(ci.high-ev['primary_joint_CP95_simultaneous_60'][1]))
 max_interval=max(max_interval,error);assert error<1e-10
 joint_by_budget[cell['B']]+=joint;reversal_by_budget[cell['B']]+=reversal
result=dict(status='passed',cells=60,arm_tables=480,pair_tables=420,max_relative_statistic_error=max_stat,max_CP_interval_error=max_interval,
 primary_joint_by_budget=dict(joint_by_budget),reversal_by_budget=dict(reversal_by_budget),source_hash_matches=True,
 probability_scope='The60 primaryjoint intervals concern unconditional all200-replicate events, not conditional accuracy or heterogeneous pooled win probabilities.')
(R/'validation/independent_summary_audit.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
