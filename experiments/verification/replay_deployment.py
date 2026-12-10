"""Independently replay all raw random draws used by the 60 displayed steps."""

from pathlib import Path
import json
import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent
EXPERIMENTS = HERE.parent
OUT = HERE / "generated"
OUT.mkdir(exist_ok=True)
z = np.load(EXPERIMENTS / "inputs" / "selected_fits.npz")
allF = z["F_current"]
plants = z["plant_index"]
records = []
for case, e, pi in [(0, 0.0, 1), (1, 1 / 3, 3)]:
    F = allF[plants == pi, :, 0]
    A = np.array([[e, 10.0], [0, 2 / 3]])
    B = np.ones(2)
    x = np.zeros((200, 64, 2, 2))
    held = np.zeros((200, 64))
    stages = []
    example = []
    rng = np.random.default_rng(np.random.SeedSequence([2026110902, case]))
    for j in range(60):
        noise = rng.standard_normal((200, 64, 3))
        y = x[:, :, :, 0] + noise[:, :, 2, None]
        u = np.empty_like(y)
        u[:, :, 0] = F[:, 0, None] * y[:, :, 0]
        if j % 2 == 0:
            held = y[:, :, 1].copy()
        u[:, :, 1] = F[:, j % 2, None] * held
        cost = y * y + u * u
        stages.append(cost.mean(axis=1))
        example.append(cost[0, 0])
        x = (
            np.einsum("ij,nrmj->nrmi", A, x)
            + u[:, :, :, None] * B
            + noise[:, :, :2, None].transpose(0, 1, 3, 2)
        )
    stage = np.stack(stages, axis=2)
    examples = np.array(example)
    old = np.load(EXPERIMENTS / "instantaneous" / "data" / f"steps_case{case}.npz")
    err = float(np.max(abs(stage - old["stage_cluster_mean"][:, :, :60])))
    ee = float(np.max(abs(examples - old["example_stage_cost"][:60])))
    assert err < 1e-9 and ee < 1e-9
    half = t.ppf(0.975, 199) * stage.std(axis=0, ddof=1) / np.sqrt(200)
    records.append(
        {
            "case": case,
            "independent_fits": 200,
            "paths_per_fit": 64,
            "displayed_steps": 60,
            "stage_cluster_mean_max_error": err,
            "first_recorded_path_max_error": ee,
            "pointwise_interval_formula": "t(.975,199) times standard deviation of 200 cluster means divided by sqrt(200)",
            "mean_first60": stage.mean(axis=0).tolist(),
            "half_width_first60": half.tolist(),
        }
    )
(OUT / "figure3_raw_noise_replay.json").write_text(json.dumps(records, indent=2) + "\n")
print(
    [{k: v for k, v in r.items() if k not in ("mean_first60", "half_width_first60")} for r in records]
)
