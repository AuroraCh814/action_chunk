"""Regenerate or verify all frozen exact static benchmark certificates."""
from pathlib import Path
from data_paths import result_path
import hashlib,json,sys,time
from static_global import global_static_benchmark

ROOT=Path(__file__).resolve().parent
EXPECTED='280c59d9c89a372e1c86861bdccc8fdd7381ba60d3bc36274baf6d039734b88e'
started=time.time()
path=ROOT/'protocol.json'
assert hashlib.sha256(path.read_bytes()).hexdigest()==EXPECTED
protocol=json.loads(path.read_text())
cases=[]
for e in protocol['structural_axis']['population_e_exact']:
    for beta in protocol['structural_axis']['population_beta_exact']:
        result=global_static_benchmark(e=e,beta=beta)
        result=dict(result,e_exact=e,beta_exact=beta,
                    J_static_lower=result['optimum_lower'],J_static_upper=result['optimum_upper'])
        cases.append(result)
if '--check' in sys.argv:
    old=json.loads(result_path('static_results.json').read_text())
    assert cases==old['cases'], 'Regenerated certificate differs'
    print('All ten exact certificates regenerate identically.')
else:
    (ROOT/'static_results.json').write_text(json.dumps(dict(step='17B.3',protocol_sha256=EXPECTED,
        elapsed_seconds=time.time()-started,cases=cases),indent=2)+'\n')
    print('Regenerated ten exact static benchmark certificates.')
