"""Exact arithmetic verification for a consolidation corollary, not a sweep."""
from fractions import Fraction as F
import json
from pathlib import Path
r=F(4,9)
original=(1+r)/(1-r**3)
chunk=1+r+r*r/2
half=(1+r/2)/((1-r/2)*(1+r*r/4))
P=F(2,9)
C=(-P**4-2*P**3+4*P**2+8*P+5)/(2*(1+2*P+P**2-P**4))
assert original==F(1053,665)
assert chunk==F(125,81)
assert half==F(891,595)
assert original-chunk==F(2168,53865)>0
assert chunk-half==F(2204,48195)>0
assert r**3/(1+4*r)==F(64,2025)>0
assert C==F(9121,3914)
assert F(19,8)-C==F(699,15656)>0
assert C-2==F(1293,3914)>0
# Verifies that a=2/3 satisfies the pure-delay threshold without approximating its root.
f=lambda z:z**3+2*z*z+2*z-1
assert f(r)>0 and r>0 and r<1  # f is strictly increasing on (0,1).
assert F(1,5)<=P<=F(1,4)
values={'a':F(2,3),'e_delay':F(0),'e_persistence':F(1,3),
 'pure_original_limit':original,'pure_chunk_limit':chunk,'pure_half_limit':half,
 'pure_original_minus_chunk':original-chunk,'pure_chunk_minus_half':chunk-half,
 'pure_memory_to_static_floor_margin':r**3/(1+4*r),
 'persistence_chunk_limit':C,'persistence_static_floor_margin':F(19,8)-C,
 'persistence_memory_to_chunk_margin':C-2}
result={key:{'exact':str(value),'decimal':float(value)} for key,value in values.items()}
out_dir = Path(__file__).resolve().parent / 'outputs'
out_dir.mkdir(exist_ok=True)
p = out_dir / 'common_pole_corollary_exact.json'
p.write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
print('All exact rational identities and strict margins passed.')
