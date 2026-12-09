"""Selection stage: fitted matrices and H10 planner only; no true plant inputs."""
from pathlib import Path
import sys,json,hashlib,time
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT.parent/'matched_memory'/'theory'))
from controller import planner
from model_calibration import select_gain,model_cost

def main():
    (ROOT/'results').mkdir(exist_ok=True)
    data=np.load(ROOT/'reference/saved_learned_models.npz')
    rows=[];t0=time.time()
    for i,(rep,budget) in enumerate(data['rep_budget']):
        A,B,C,K=(data[name][i] for name in ['A','B','C','K'])
        k0=float((planner(A,B,C,H=10)[0]@K).item())
        selected=select_gain(A,B,C,K,k0)
        selected.update(index=i,rep=int(rep),B=int(budget),H=10,
                        baseline_model_evaluation=model_cost(A,B,C,K,k0),
                        saved_residual_variance=float(data['residual_variance'][i]))
        rows.append(selected)
    result={'protocol_sha256':hashlib.sha256((ROOT/'protocol.json').read_bytes()).hexdigest(),
            'selector_code_sha256':hashlib.sha256((ROOT/'analysis/model_calibration.py').read_bytes()).hexdigest(),
            'rows':rows,'elapsed_seconds':time.time()-t0,'true_plant_used_for_selection':False}
    (ROOT/'results/selected_gains.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    from collections import Counter
    print(json.dumps({'status_counts':dict(Counter(r['status'] for r in rows)),
                      'elapsed_seconds':result['elapsed_seconds']},indent=2))
if __name__=='__main__':main()
