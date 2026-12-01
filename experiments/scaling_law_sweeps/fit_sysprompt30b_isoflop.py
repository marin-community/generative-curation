# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Fit isoFLOP curves and compute-optimal scaling laws for the sysprompt delphi grid.

Reads the 234 result JSONs of the `sysprompt30b_iso_{A,C,D}` Experiment B grid, fits a
quadratic in log(params) to each condition's bits-per-byte curve at each budget, and fits
power laws to the per-budget minima: N* = a * C^alpha and L* = E + B * C^-beta (with a log-log
fit of L* as a fallback when the irreducible-term fit does not converge).

Refuses to run unless every budget has its full candidate set in every condition.

    uv run python experiments/scaling_law_sweeps/fit_sysprompt30b_isoflop.py --out /tmp/isoflop_fit.json
"""

import argparse
import collections
import json
import math

import fsspec
import numpy as np
from scipy.optimize import curve_fit

from experiments.scaling_law_sweeps import curation_plan

RESULTS = "gs://marin-us-central1/metadata/data_curation_isoflop_results/"
CONDITIONS = {"C": "doc-matched", "D": "mix50", "A": "sysprompt"}
T_TARGET = 20e12
METRICS = ("eval/bpb", "eval/paloma/bpb", "eval/uncheatable_eval/bpb", "eval/lima/bpb")


def load() -> tuple[dict, dict]:
    """(points[(cond, budget)] -> [(params, tokens, {metric: value}, run_name)], expected[budget])."""
    fs = fsspec.filesystem("gcs")
    points = collections.defaultdict(list)
    for path in fs.ls(RESULTS):
        if "sysprompt30b_iso_" not in path:
            continue
        with fs.open(path) as f:
            r = json.load(f)
        cond = r["plan"]["method_name"].split("_iso_")[1]
        points[(cond, r["plan"]["budget_flops"])].append(
            (
                r["model"]["total_trainable_params"],
                r["tokens"]["tokens_trained"],
                {m: r["eval"][m] for m in METRICS if m in r["eval"]},
                r["plan"]["run_name"],
            )
        )
    expected = collections.Counter(
        p.budget for p in curation_plan.enumerate_plans([curation_plan.METHODS["sysprompt30b_iso_C"]], [("B", T_TARGET)])
    )
    return points, dict(expected)


def parabola_min(params: list[int], values: list[float]) -> tuple[float, float, float]:
    """(N*, L*, curvature) from a quadratic fit of loss against log(params)."""
    x = np.log(np.asarray(params, dtype=float))
    c2, c1, c0 = np.polyfit(x, np.asarray(values), 2)
    if c2 <= 0:
        raise ValueError(f"non-convex isoFLOP curve (c2={c2:.4g})")
    xo = -c1 / (2 * c2)
    return math.exp(xo), c0 - c1**2 / (4 * c2), c2


def power_law_fits(budgets: list[float], n_opt: list[float], l_opt: list[float]) -> dict:
    c = np.asarray(budgets)
    alpha, log_a = np.polyfit(np.log(c), np.log(n_opt), 1)
    out = {"N_opt": {"a": math.exp(log_a), "alpha": alpha}}
    try:
        popt, _ = curve_fit(
            lambda x, e, b, beta: e + b * np.power(x / 1e18, -beta),
            c,
            np.asarray(l_opt),
            p0=(0.7, 0.5, 0.3),
            maxfev=20000,
        )
        out["L_opt"] = {"form": "E + B * (C/1e18)^-beta", "E": popt[0], "B": popt[1], "beta": popt[2]}
    except RuntimeError:
        slope, log_k = np.polyfit(np.log(c), np.log(l_opt), 1)
        out["L_opt"] = {"form": "k * C^slope (log-log fallback)", "k": math.exp(log_k), "slope": slope}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True, help="Where to write the fitted numbers as JSON.")
    a = ap.parse_args()

    points, expected = load()
    budgets = sorted(expected)
    missing = [
        (c, b, len(points[(c, b)]), n) for b, n in expected.items() for c in CONDITIONS if len(points[(c, b)]) != n
    ]
    if missing:
        raise SystemExit(f"grid incomplete, refusing to fit: {missing}")

    result = {"budgets": budgets, "per_budget": {}, "laws": {}, "metrics": list(METRICS)}
    for metric in METRICS:
        per = {}
        for cond in CONDITIONS:
            n_opt, l_opt = [], []
            for b in budgets:
                pts = sorted(points[(cond, b)])
                n, l, curv = parabola_min([p[0] for p in pts], [p[2][metric] for p in pts])
                best = min(pts, key=lambda p: p[2][metric])
                per.setdefault(cond, {})[b] = {
                    "N_opt": n,
                    "L_opt": l,
                    "curvature": curv,
                    "best_measured": best[2][metric],
                    "best_params": best[0],
                    "n_points": len(pts),
                }
                n_opt.append(n)
                l_opt.append(l)
            result["laws"].setdefault(metric, {})[cond] = power_law_fits(budgets, n_opt, l_opt)
        result["per_budget"][metric] = per

    with fsspec.open(a.out, "w") as f:
        json.dump(result, f, indent=2, default=float)
    print(f"fitted {len(budgets)} budgets x {len(CONDITIONS)} conditions x {len(METRICS)} metrics -> {a.out}")


if __name__ == "__main__":
    main()
