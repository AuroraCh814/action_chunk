#!/usr/bin/env python3
"""Plot the finite-system comparison between static feedback and a two-action chunk.

Usage:
    python experiments/verification/plot_regime_map.py

The input archive has 183 primary cells and one separately labelled reference.
Only primary cells are drawn.  All archived signs are independently checked
against the saved costs and their archived comparison tolerances before export.
"""

from __future__ import annotations
import numpy as np
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")


DEFAULT_DATA = Path(__file__).resolve().parents[1] / "population" / "population_results.json"
CLASS_SPECS = [
    ("removable_by_static_witness", "Static gain improves", "o", "#B64342"),
    ("resistant_by_class_bound", "Chunk below static bound", "^", "#0F4D92"),
    ("unresolved", "Unresolved by bounds", "D", "#767676"),
]


def classify(row: dict) -> str:
    tol = row["tolerance"]
    lower = row["static_lower_bound"] - row["J_chunk"]
    upper = row["J_static_witness"] - row["J_chunk"]
    assert np.isclose(lower, row["Gamma_lower"], rtol=0, atol=1e-12)
    assert np.isclose(upper, row["Gamma_upper"], rtol=0, atol=1e-12)
    assert lower <= upper
    if lower > tol:
        result = "resistant_by_class_bound"
    elif upper < -tol:
        result = "removable_by_static_witness"
    else:
        result = "unresolved"
    assert result == row["static_sign"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument(
        "--output-dir", type=Path, default=Path(__file__).resolve().parent / "generated"
    )
    args = parser.parse_args()
    raw = args.data.read_bytes()
    archive = json.loads(raw)
    rows = sorted((r for r in archive if r["case"] == "primary"), key=lambda r: (r["c"], r["index"]))
    assert len(archive) == 184 and len(rows) == 183
    assert {r["c"] for r in rows} == {3, 10, 30}
    for c in (3, 10, 30):
        selected = [r for r in rows if r["c"] == c]
        assert [r["index"] for r in selected] == list(range(61))
    for row in rows:
        assert row["a"] == 2 / 3 and row["H"] == 10
        assert row["e"] == row["index"] / 180
        assert row["tolerance"] == 1e-9 * max(1, abs(row["J_original"]))
        assert row["J_original"] - row["J_chunk"] > row["tolerance"]
        classify(row)

    counts = Counter(r["static_sign"] for r in rows)
    assert dict(counts) == {
        "removable_by_static_witness": 151,
        "unresolved": 10,
        "resistant_by_class_bound": 22,
    }

    # Compact paper dimensions, serif typography, print-safe shape encoding,
    # minimal axes, frameless legend, and vector output follow figures4papers
    # design principles.  Markers are never connected or interpolated.
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["STIX Two Text", "STIXGeneral", "DejaVu Serif"],
            "mathtext.fontset": "stix",
            "font.size": 9.5,
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 10,
            "legend.fontsize": 8.8,
            "axes.linewidth": 0.65,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": "white",
        }
    )
    fig, ax = plt.subplots(figsize=(6.3, 1.8))
    fig.subplots_adjust(left=0.098, right=0.976, bottom=0.31, top=0.77)
    positions = {3: 2, 10: 1, 30: 0}
    for y in positions.values():
        ax.axhline(y, color="#E3E3E3", linewidth=0.5, zorder=0)
    handles = []
    for code, label, marker, color in CLASS_SPECS:
        selected = [r for r in rows if r["static_sign"] == code]
        facecolor = "white" if code == "unresolved" else color
        ax.scatter(
            [r["e"] for r in selected],
            [positions[r["c"]] for r in selected],
            s=12.5 if marker != "^" else 17,
            marker=marker,
            facecolors=facecolor,
            edgecolors=color,
            linewidths=0.65,
            zorder=3,
            clip_on=False,
        )
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker=marker,
                markersize=4.2,
                markerfacecolor=facecolor,
                markeredgecolor=color,
                markeredgewidth=0.65,
                label=label,
            )
        )
    ax.set_xlim(-0.003, 1 / 3 + 0.003)
    ax.set_ylim(-0.45, 2.45)
    ax.set_yticks([2, 1, 0], [r"$c=3$", r"$c=10$", r"$c=30$"])
    ax.tick_params(axis="y", length=0, pad=7)
    ax.tick_params(axis="x", direction="out", length=2.6, width=0.65, pad=3)
    ax.set_xticks([0, 1 / 12, 1 / 6, 1 / 4, 1 / 3], [r"$0$", r"$1/12$", r"$1/6$", r"$1/4$", r"$1/3$"])
    ax.set_xlabel(r"Observed persistence $e$", labelpad=3)
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.53, 1.01),
        ncol=3,
        handlelength=0.8,
        handletextpad=0.5,
        columnspacing=1.7,
        borderaxespad=0.65,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        args.output_dir / "regime_map.pdf",
        metadata={
            "Title": "Sampled population regimes",
            "Subject": "183 sampled plants; analytic static floor and feasible witness",
            "Creator": "plot_regime_map.py",
        },
    )
    fig.savefig(args.output_dir / "regime_map.png", dpi=600)
    plt.close(fig)

    summary = {
        "source_filename": args.data.name,
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "primary_cells": len(rows),
        "excluded_reference_cells": 1,
        "parameters": {"a": "2/3", "beta": 0, "H": 10, "c": [3, 10, 30], "e": "i/180, i=0,...,60"},
        "counts": dict(counts),
        "counts_by_c": {
            str(c): dict(Counter(r["static_sign"] for r in rows if r["c"] == c)) for c in (3, 10, 30)
        },
        "classification_rules": {
            "removable_by_static_witness": "J_static_witness - J_chunk < -tolerance",
            "resistant_by_class_bound": "static_lower_bound - J_chunk > tolerance",
            "unresolved": "neither of the above; does not establish zero gap",
            "tolerance": "1e-9 * max(1, abs(J_original))",
        },
        "all_chunks_improve_original": True,
        "new_optimization_or_simulation_runs": 0,
        "continuous_boundary_claim": False,
    }
    (args.output_dir / "regime_map_metadata.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"counts": dict(counts), "output_dir": str(args.output_dir)}))


if __name__ == "__main__":
    main()
