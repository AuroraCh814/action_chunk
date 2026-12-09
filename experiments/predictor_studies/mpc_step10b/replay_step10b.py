"""Step 10B: fixed-case replay, changing only the numerical leaf budget.

The Step 10A selector is imported unchanged. True costs are read only after
all three selector calls for a case and are used for audit, never selection.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
import concurrent.futures as cf
import hashlib
import json
import multiprocessing as mp
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
# The cumulative archive places mpc_step10a beside mpc_step10b; the working
# directory retains the prior checkpoint beneath baseline. Path-only change.
BASE = HERE.parent / "mpc_step10a"
if not BASE.is_dir():
    BASE = HERE.parent / "baseline" / "mpc_step10a"
sys.path.insert(0, str(BASE))
from step10a_selector import select

BUDGETS = (16, 64, 256)
CASES = ("beneficial", "harmful", "near_tie")
SOURCE_NAMES = ("step10a_selector.py", "step10a_raw.json", "step10a_sufficient_statistics.npz")


def sha_file(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha_array(a):
    a = np.ascontiguousarray(a, dtype=np.float64)
    return hashlib.sha256(a.tobytes()).hexdigest()


def initialize():
    global RAW, ARR, RECORDS
    RAW = json.loads((BASE / "step10a_raw.json").read_text())
    with np.load(BASE / "step10a_sufficient_statistics.npz") as z:
        ARR = {k: z[k] for k in ("F", "identification_scatter")}
    RECORDS = {(r["fit_index"], r["N_id"]): r for r in RAW["records"]}


def run_one(i):
    f = RAW["fits"][i]
    old = RECORDS[(i, 131072)]
    si = old["identification_scatter_index"]
    F = ARR["F"][i, :, :1].copy()
    S = ARR["identification_scatter"][si].copy()
    hashes = dict(F=sha_array(F), identification_scatter=sha_array(S))
    outcomes = []
    for budget in BUDGETS:
        start = time.perf_counter()
        decision = select(F, S, 131072, delta=0.05, max_leaves=budget)
        elapsed = time.perf_counter() - start
        outcomes.append(dict(budget=budget, seconds=elapsed, selector=decision))

    # No truth-dependent quantities are consulted above this line.
    prev = old["selector"]
    replay = outcomes[0]["selector"]
    assert replay["choice"] == prev["choice"]
    assert replay["gate"] == prev["gate"]
    assert replay["confidence"] == prev["confidence"]
    if replay.get("gap") is not None:
        gap_diff = float(np.max(np.abs(np.array(replay["gap"]) - np.array(prev["gap"]))))
        assert gap_diff < 1e-10, (i, gap_diff)
    else:
        gap_diff = 0.0
    for outcome in outcomes:
        dec = outcome["selector"]
        assert dec["confidence"] == replay["confidence"]
        choice = dec["choice"]
        stable = bool(f["stable"])
        true_gap = f["gap"]
        correct_sign = bool(stable and ((choice == 1 and true_gap > 0) or (choice == 2 and true_gap < 0)))
        outcome["wrong_certificate"] = bool(choice and not correct_sign)
        gap = dec.get("gap")
        outcome["gap_contains_true_cost_difference"] = bool(stable and gap is not None and gap[0] <= true_gap <= gap[1])
        outcome["gap_width"] = float(gap[1] - gap[0]) if gap is not None else None
    assert hashes == dict(F=sha_array(F), identification_scatter=sha_array(S))
    return dict(case=f["case"], rep=f["rep"], fit_index=i,
                identification_scatter_index=si, history=1, N_fit=8192, N_id=131072,
                hashes=hashes, baseline_gap_max_abs_difference=gap_diff,
                base_confidence_contains_truth=old["base_confidence_contains_truth"],
                box_contains_truth=old["box_contains_truth"],
                stable=f["stable"], true_costs=f["costs"], true_gap=f["gap"],
                outcomes=outcomes)


def describe(values):
    v = np.array([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if not len(v):
        return None
    return dict(n=int(len(v)), minimum=float(v.min()), median=float(np.median(v)),
                mean=float(v.mean()), maximum=float(v.max()),
                q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)))


def summarize(rows, runtime, before, after):
    groups = []
    for case in (*CASES, "all"):
        rr = [r for r in rows if case == "all" or r["case"] == case]
        for k, budget in enumerate(BUDGETS):
            oo = [r["outcomes"][k] for r in rr]
            groups.append(dict(case=case, budget=budget, count=len(rr),
                certified=sum(o["selector"]["choice"] != 0 for o in oo),
                choice_1=sum(o["selector"]["choice"] == 1 for o in oo),
                choice_2=sum(o["selector"]["choice"] == 2 for o in oo),
                gate=sum(bool(o["selector"]["gate"]) for o in oo),
                wrong_certificates=sum(o["wrong_certificate"] for o in oo),
                interval_misses=sum(not o["gap_contains_true_cost_difference"] for o in oo),
                interval_misses_on_base_coverage=sum(not o["gap_contains_true_cost_difference"] and r["base_confidence_contains_truth"] for r, o in zip(rr, oo)),
                widths=describe([o["gap_width"] for o in oo]),
                seconds=describe([o["seconds"] for o in oo]),
                leaves=describe([o["selector"].get("leaves") for o in oo]),
                evaluations=describe([o["selector"]["evaluations"] for o in oo])))
    return dict(cohort_size=len(rows), independent_replications=300,
                budgets=list(BUDGETS), groups=groups, wall_seconds=runtime,
                sum_selector_seconds=sum(o["seconds"] for r in rows for o in r["outcomes"]),
                max_baseline_gap_difference=max(r["baseline_gap_max_abs_difference"] for r in rows),
                source_hashes_before=before, source_hashes_after=after,
                source_unchanged=before == after,
                truth_coverage=sum(r["base_confidence_contains_truth"] for r in rows),
                replay_not_new_independent_data=True,
                timing_note="Each budget is run independently from the root box; timings include contention among six workers. Early stopping at the first certified sign is unchanged from Step 10A.")


def main():
    HERE.mkdir(exist_ok=True, parents=True)
    raw = json.loads((BASE / "step10a_raw.json").read_text())
    cohort = [i for i, f in enumerate(raw["fits"])
              if f["history"] == 1 and f["N_fit"] == 8192 and f["case"] in CASES]
    assert len(cohort) == 300
    for case in CASES:
        assert sorted(raw["fits"][i]["rep"] for i in cohort if raw["fits"][i]["case"] == case) == list(range(100))
    hashes = {n: sha_file(BASE / n) for n in SOURCE_NAMES}
    protocol = dict(step="10B", question="Which Step 10A abstentions disappear when only numerical enclosure effort changes?",
                    scope="Replay of saved fits and identification statistics; no new data or controller fitting.",
                    cases=list(CASES), replicates=list(range(100)), history=1, N_fit=8192, N_id=131072,
                    H=10, h=[1, 2], budgets=list(BUDGETS), delta=0.05, workers=6,
                    cohort_fit_indices=cohort, source_hashes=hashes,
                    confidence_set="Exactly the unchanged Step 10A confidence rectangle at each saved case.",
                    stopping="Unchanged selector stops at first certified sign or requested leaf budget; maximum primary budget 256.",
                    primary_metrics=["baseline replay agreement", "certification count", "stability/enclosure gate", "interval width", "wall time per independent budget run", "wrong certificates", "interval misses"],
                    interpretation="Differences across budgets are numerical effects at fixed data, fit and uncertainty set. Persistent abstention is not automatically statistical ambiguity.",
                    preparation="Protocol written before any new cohort selector evaluation.")
    protocol_path = HERE / "protocol_step10b.json"
    protocol_path.write_text(json.dumps(protocol, indent=2) + "\n")
    print("Protocol committed before replay: 300 saved cases; budgets 16,64,256; 6 workers.", flush=True)
    start = time.perf_counter()
    rows = []
    ctx = mp.get_context("spawn")
    with (HERE / "replay_results.jsonl").open("w") as stream:
        with cf.ProcessPoolExecutor(max_workers=6, mp_context=ctx, initializer=initialize) as pool:
            futures = {pool.submit(run_one, i): i for i in cohort}
            for future in cf.as_completed(futures):
                row = future.result()
                rows.append(row)
                stream.write(json.dumps(row) + "\n")
                stream.flush()
                if len(rows) % 10 == 0:
                    print(f"Completed {len(rows)}/300 cases; elapsed {time.perf_counter()-start:.1f} s", flush=True)
    rows.sort(key=lambda r:r["fit_index"])
    after = {n: sha_file(BASE / n) for n in SOURCE_NAMES}
    assert hashes == after
    summary = summarize(rows, time.perf_counter()-start, hashes, after)
    (HERE / "replay_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"completed": len(rows), "seconds": summary["wall_seconds"], "source_unchanged": summary["source_unchanged"]}), flush=True)
    for g in summary["groups"]:
        print(json.dumps({k:g[k] for k in ("case","budget","count","certified","choice_1","choice_2","wrong_certificates")}), flush=True)


if __name__ == "__main__":
    main()
