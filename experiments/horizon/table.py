"""Print mean stationary costs and paired differences in working-draft Table 1."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import t


CONTROLLERS = {
    "h1": "Original",
    "h2": "Two-action chunk",
    "half": "Half gain",
    "oracle": "Static oracle",
}


def estimate(samples):
    mean = np.mean(samples)
    half_width = t.ppf(0.975, len(samples) - 1) * np.std(samples, ddof=1) / np.sqrt(len(samples))
    return f"{mean:.3f} ± {half_width:.3f}"


def main():
    costs = defaultdict(dict)
    source = Path(__file__).parent / "data" / "controller_costs.csv"
    with source.open(newline="") as file:
        for row in csv.DictReader(file):
            if row["controller"] in CONTROLLERS:
                key = (float(row["e"]), int(row["replicate"]))
                costs[key][row["controller"]] = float(row["stationary_cost"])

    for persistence in sorted({e for e, _ in costs}):
        fits = [costs[key] for key in sorted(costs) if key[0] == persistence]
        chunk = np.array([fit["h2"] for fit in fits])
        print(f"e = {persistence:.6g} ({len(fits)} fits)")
        print(f"{'Controller':<20} {'Cost':>20} {'Cost minus chunk':>20}")
        for controller, label in CONTROLLERS.items():
            values = np.array([fit[controller] for fit in fits])
            cost = f"{values[0]:.3f}" if controller == "oracle" else estimate(values)
            gap = "0" if controller == "h2" else estimate(values - chunk)
            print(f"{label:<20} {cost:>20} {gap:>20}")
        print()


if __name__ == "__main__":
    main()
