"""Join predetermined replay cases with independently verified witnesses."""
import collections
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent

def main():
    replay={r['fit_index']:r for r in map(json.loads,(HERE/'replay_results.jsonl').read_text().splitlines())}
    witnesses={r['fit_index']:r for r in map(json.loads,(HERE/'witness_results.jsonl').read_text().splitlines())}
    assert len(replay)==len(witnesses)==300 and replay.keys()==witnesses.keys()
    counts=collections.Counter();rows=[]
    for i,r in sorted(replay.items()):
        w=witnesses[i]
        assert r['hashes']['F']==w['F_sha256']
        assert r['hashes']['identification_scatter']==w['S_sha256']
        before=r['outcomes'][0]['selector']['choice']
        after=r['outcomes'][-1]['selector']['choice']
        if before:label='already_certified'
        elif after:label='resolved_by_numerical_refinement'
        elif w['classification']=='original_pivot_set_ambiguous':label='original_pivot_set_ambiguity_witnessed'
        elif w['classification']=='rectangle_ambiguous_only':label='rectangle_ambiguity_only_witnessed'
        else:label='unresolved_at_fixed_budget'
        if after:
            assert not w['C'].get('opposite_verified') and not w['B'].get('opposite_verified')
        counts[label]+=1
        rows.append(dict(fit_index=i,case=r['case'],rep=r['rep'],classification=label,
                         gate=r['outcomes'][-1]['selector']['gate']))
    by_case={c:dict(collections.Counter(r['classification'] for r in rows if r['case']==c))
             for c in ('beneficial','harmful','near_tie')}
    result=dict(total=300,counts=dict(counts),by_case=by_case,rows=rows)
    (HERE/'diagnostic_classification.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(dict(counts),indent=2))

if __name__=='__main__':main()
