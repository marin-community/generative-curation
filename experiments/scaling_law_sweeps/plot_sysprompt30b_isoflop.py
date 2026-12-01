# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Comparison figures for the sysprompt delphi isoFLOP grid, from delphi's own fit.

All numbers come from `marin.scaling_laws.fit_scaling_laws` run over the three conditions together:
a robust quadratic in log10(tokens) per (condition, budget) gives the optimal tokens D* and the
loss at that optimum, and D* = A * C^alpha is fit per condition. Delphi has no loss-versus-compute
law, so no figure extrapolates loss.

Delphi's own plots (`create_isoflop_plot`, `create_scaling_plot`) assume one dataset: they color by
budget and draw every dataset's scaling fit in one color. This script draws the same fitted
quantities with one fixed color, marker and direct label per condition, and writes PNGs:

- `isoflop_curves.png`  loss vs tokens per budget, all three conditions with delphi's quadratic fits
- `gap_to_control.png`  per-budget fitted-minimum difference from doc-matched, one panel per eval set,
                        with the control's 998M three-seed spread shaded as the noise band
- `frontier.png`        delphi's fitted minimum loss at each budget (observed budgets only)
- `optimal_tokens.png`  delphi's D* per budget with the D* = A * C^alpha law; dotted to 2e21
- `chinchilla_<condition>.png`  isoFLOP curves and the projected frontier on one plot, per condition
- `frontier_forecast.png` (+ `_all_evals`)  the curation sweeps' loss forecast, L = A * C^-beta through
                        the delphi minima, projected to 1e27 FLOPs (no loss floor)

    uv run python experiments/scaling_law_sweeps/plot_sysprompt30b_isoflop.py --out plots/sysprompt30b_isoflop_20T/figures
"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
from marin.scaling_laws.isoflop_analysis import fit_scaling_laws

from experiments.scaling_law_sweeps.plot_curation_isoflop import (
    DEFAULT_RESULTS_PREFIX,
    PROJECTION_MAX_FLOPS,
    _fit_loss_vs_x,
    load_summaries,
    summary_to_record,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Condition -> registered sweep method. The method names are fixed by the runs' paths and result files.
METHODS = {"doc_matched": "sysprompt30b_iso_C", "mix50": "sysprompt30b_iso_D", "sysprompt": "sysprompt30b_iso_A"}
# Validated categorical slots 1-3 on the light surface; identity also carried by marker and direct label.
# mix50 and the control nearly coincide, so mix50 is drawn as larger hollow squares under the control's
# smaller solid circles: both stay visible where they overlap.
STYLE = {
    "doc_matched": {
        "name": "doc-matched (control)",
        "color": "#2a78d6",
        "marker": "o",
        "ms": 5.5,
        "hollow": False,
        "z": 4,
    },
    "mix50": {"name": "mix50", "color": "#eb6834", "marker": "s", "ms": 9, "hollow": True, "z": 3},
    "sysprompt": {"name": "sysprompt", "color": "#1baf7a", "marker": "^", "ms": 7.5, "hollow": False, "z": 3},
}
SURFACE, INK, MUTED, GRID = "#fcfcfb", "#1f1f1e", "#6b6a63", "#e6e5df"
METRICS = {
    "eval/bpb": "Headline held-out mix",
    "eval/paloma/bpb": "Paloma",
    "eval/uncheatable_eval/bpb": "Uncheatable",
    "eval/lima/bpb": "LIMA",
}
EXPERIMENT_TAG = "expB_T20T"
# SD of the doc-matched control's eval/bpb across three training seeds at 998M (SYSPROMPT30B_EPOCHS_AND_1B.md).
SEED_SD = 0.0018
PREDICT_AT = 2e21


def delphi_fits(summaries: list[dict]) -> dict:
    """{metric: FitScalingLawsResult} from one delphi fit over all three conditions."""
    out = {}
    for metric in METRICS:
        records = [r for s in summaries if (r := summary_to_record(s, metric)) is not None]
        out[metric] = fit_scaling_laws(records)
    return out


def minima_table(result) -> dict:
    """{cond: {flops: MinimaRecord}}."""
    table = {c: {} for c in METHODS}
    by_label = {v: k for k, v in METHODS.items()}
    for m in result.minima_records:
        table[by_label[m.label]][m.flops] = m
    return table


def style_axes(ax) -> None:
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=9)


def new_fig(*args, **kwargs):
    fig, axes = plt.subplots(*args, **kwargs)
    fig.patch.set_facecolor(SURFACE)
    return fig, axes


def marker_kw(cond: str) -> dict:
    s = STYLE[cond]
    if s["hollow"]:
        return {"marker": s["marker"], "markerfacecolor": SURFACE, "markeredgecolor": s["color"], "markeredgewidth": 2}
    return {"marker": s["marker"], "markerfacecolor": s["color"], "markeredgecolor": SURFACE, "markeredgewidth": 1.2}


def series(ax, xs, ys, cond, ls="-") -> None:
    s = STYLE[cond]
    ax.plot(
        xs,
        ys,
        color=s["color"],
        lw=2 if cond != "doc_matched" else 1.6,
        ls=ls,
        ms=s["ms"],
        zorder=s["z"],
        **marker_kw(cond),
    )


def scatter(ax, xs, ys, cond, scale=1.0) -> None:
    s = STYLE[cond]
    ax.plot(xs, ys, ls="none", ms=s["ms"] * scale, zorder=s["z"] + 1, **marker_kw(cond))


def spread_labels(ax, x, ends: dict, fmt=lambda c: STYLE[c]["name"], gap=13) -> None:
    """Direct labels at the right end, ordered by value and spaced so they never overlap."""
    # Work in display points: start each label at its own line end, then push upward only as far as
    # needed to keep `gap` points between consecutive labels.
    fig = ax.figure
    fig.canvas.draw()
    to_pts = 72.0 / fig.dpi
    order = sorted(ends, key=lambda c: ends[c])
    desired = [ax.transData.transform((x, ends[c]))[1] * to_pts for c in order]
    placed = []
    for y in desired:
        placed.append(max(y, placed[-1] + gap) if placed else y)
    for cond, want, got in zip(order, desired, placed, strict=True):
        label_end(ax, x, ends[cond], fmt(cond), dy=got - want)


def label_end(ax, x, y, text, dy=0.0) -> None:
    ax.annotate(text, (x, y), xytext=(6, dy), textcoords="offset points", color=INK, fontsize=9, va="center")


def isoflop_figure(summaries: list[dict], result, out: Path) -> None:
    metric = "eval/bpb"
    points = {}
    for s in summaries:
        r = summary_to_record(s, metric)
        points.setdefault((r.label, r.flops), []).append((r.tokens, r.metric))
    budgets = sorted({f for _, f in points})
    fig, axes = new_fig(2, 4, figsize=(15, 7.5))
    for ax, b in zip(axes.flat, budgets, strict=False):
        style_axes(ax)
        for cond, method in METHODS.items():
            s = STYLE[cond]
            pts = sorted(points[(method, b)])
            t = np.array([p[0] for p in pts])
            ax.scatter(
                t, [p[1] for p in pts], color=s["color"], marker=s["marker"], s=28, edgecolor=SURFACE, lw=1, zorder=3
            )
            q = result.fit_curves[(method, b)]
            lx = np.linspace(np.log10(t.min()), np.log10(t.max()), 80)
            ax.plot(10**lx, q.a * lx**2 + q.b * lx + q.c, color=s["color"], lw=1.5)
        ax.set_xscale("log")
        ax.set_title(f"{b:.1e} FLOPs", color=INK, fontsize=10, loc="left")
        ax.set_xlabel("Training tokens", color=MUTED, fontsize=9)
    legend_ax = axes.flat[-1]
    legend_ax.axis("off")
    for cond in METHODS:
        s = STYLE[cond]
        legend_ax.plot([], [], ls="-", color=s["color"], ms=s["ms"], label=s["name"], **marker_kw(cond))
    legend_ax.legend(loc="center", frameon=False, fontsize=11, labelcolor=INK)
    for ax in axes[:, 0]:
        ax.set_ylabel("bits/byte (headline mix)", color=MUTED)
    fig.suptitle(
        "IsoFLOP curves: every delphi model size per budget, with delphi's quadratic fit in log10(tokens)",
        color=INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out / "isoflop_curves.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def gap_figure(fits: dict, out: Path) -> None:
    fig, axes = new_fig(2, 2, figsize=(11, 7.5), sharex=True)
    for ax, (metric, title) in zip(axes.flat, METRICS.items(), strict=True):
        table = minima_table(fits[metric])
        budgets = sorted(table["doc_matched"])
        style_axes(ax)
        ax.axhspan(-2 * SEED_SD, 2 * SEED_SD, color=GRID, lw=0)
        ax.axhline(0, color=MUTED, lw=1)
        for cond in ("mix50", "sysprompt"):
            gaps = [table[cond][b].loss_at_optimal - table["doc_matched"][b].loss_at_optimal for b in budgets]
            series(ax, budgets, gaps, cond)
            label_end(ax, budgets[-1], gaps[-1], STYLE[cond]["name"], dy=8)
        ax.set_xscale("log")
        ax.set_xlim(budgets[0] / 1.5, budgets[-1] * 4)
        ax.set_title(title, color=INK, fontsize=11, loc="left")
    for ax in axes[1]:
        ax.set_xlabel("Training compute (FLOPs)", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fitted min bits/byte − control", color=MUTED)
    fig.suptitle(
        "Gap to the no-prompt control at each compute budget (above zero = worse)",
        color=INK,
        fontsize=13,
        x=0.06,
        ha="left",
    )
    fig.text(
        0.06,
        0.005,
        f"Shaded: ±2 SD of the control across 3 training seeds at 998M (SD {SEED_SD}). "
        "Each point is delphi's fitted minimum at that budget; one training seed per run.",
        color=MUTED,
        fontsize=8.5,
    )
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out / "gap_to_control.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def frontier_figure(fits: dict, out: Path) -> None:
    table = minima_table(fits["eval/bpb"])
    budgets = sorted(table["doc_matched"])
    fig, ax = new_fig(figsize=(8.5, 5.5))
    style_axes(ax)
    ends = {}
    for cond in ("sysprompt", "mix50", "doc_matched"):
        ys = [table[cond][b].loss_at_optimal for b in budgets]
        series(ax, budgets, ys, cond)
        ends[cond] = ys[-1]
    ax.set_xscale("log")
    ax.set_xlim(budgets[0] / 1.5, budgets[-1] * 5)
    ax.set_xlabel("Training compute (FLOPs)", color=MUTED)
    ax.set_ylabel("Fitted min bits/byte (headline mix)", color=MUTED)
    ax.set_title(
        "Compute-optimal loss: mix50 overlaps the control, sysprompt sits above", color=INK, fontsize=12, loc="left"
    )
    fig.tight_layout()
    spread_labels(ax, budgets[-1], ends)
    fig.savefig(out / "frontier.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def forecast_panel(ax, result, metric_title: str, label: bool) -> dict:
    """The curation sweeps' loss-frontier forecast for one metric: L = A * C^-beta through each condition's
    delphi minima (`_fit_loss_vs_x`), projected from just below the smallest budget to PROJECTION_MAX_FLOPS."""
    table = minima_table(result)
    budgets = sorted(table["doc_matched"])
    style_axes(ax)
    ax.axvspan(budgets[-1], PROJECTION_MAX_FLOPS, color=GRID, alpha=0.45, lw=0)
    ends, fits = {}, {}
    c_range = np.logspace(np.log10(budgets[0]) - 0.3, np.log10(PROJECTION_MAX_FLOPS), 200)
    for cond in ("sysprompt", "mix50", "doc_matched"):
        s = STYLE[cond]
        losses = [table[cond][b].loss_at_optimal for b in budgets]
        a, beta = _fit_loss_vs_x(budgets, losses)
        fits[cond] = {"A": a, "beta": beta}
        ax.plot(c_range, a * c_range ** (-beta), color=s["color"], lw=1.6, ls="--", zorder=s["z"])
        scatter(ax, budgets, losses, cond)
        ends[cond] = a * PROJECTION_MAX_FLOPS ** (-beta)
    ax.set_xscale("log")
    ax.set_xlim(budgets[0] / 3, PROJECTION_MAX_FLOPS * (3000 if label else 1.5))
    ax.set_title(metric_title, color=INK, fontsize=11, loc="left")
    return {"ends": ends, "fits": fits}


def forecast_figure(fits: dict, out: Path) -> dict:
    """Headline loss-frontier forecast, plus a 2x2 version across all four evaluation sets."""
    fig, ax = new_fig(figsize=(10, 6))
    info = forecast_panel(ax, fits["eval/bpb"], "", label=True)
    ax.set_xlabel("Training compute (FLOPs)", color=MUTED)
    ax.set_ylabel("Fitted min bits/byte (headline mix)", color=MUTED)
    ax.set_title(
        "Loss frontier with power-law forecast (L = A·C^−β through delphi's per-budget minima)",
        color=INK,
        fontsize=12,
        loc="left",
    )
    ax.text(0.37, 0.03, "projection", color=MUTED, fontsize=9, transform=ax.transAxes)
    fig.text(
        0.01,
        0.005,
        "Pure power law, no irreducible-loss floor: loss keeps falling at every scale, so far projections are "
        "optimistic in absolute terms. Points: observed budgets 3e18-3e20.",
        color=MUTED,
        fontsize=8,
    )
    for cond in METHODS:
        ax.plot(
            [],
            [],
            ls="--",
            color=STYLE[cond]["color"],
            ms=STYLE[cond]["ms"],
            label=f"{STYLE[cond]['name']} (β = {info['fits'][cond]['beta']:.4f})",
            **marker_kw(cond),
        )
    ax.legend(loc="upper right", frameon=False, fontsize=10, labelcolor=INK)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    spread_labels(
        ax,
        PROJECTION_MAX_FLOPS,
        info["ends"],
        fmt=lambda c: f"{STYLE[c]['name']}: β = {info['fits'][c]['beta']:.4f}",
        gap=14,
    )
    fig.savefig(out / "frontier_forecast.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)

    fig, axes = new_fig(2, 2, figsize=(12, 8))
    per_metric = {}
    for ax, (metric, title) in zip(axes.flat, METRICS.items(), strict=True):
        per_metric[metric] = forecast_panel(ax, fits[metric], title, label=False)["fits"]
    for ax in axes[1]:
        ax.set_xlabel("Training compute (FLOPs)", color=MUTED)
    for ax in axes[:, 0]:
        ax.set_ylabel("Fitted min bits/byte", color=MUTED)
    legend_ax = axes.flat[1]
    for cond in METHODS:
        legend_ax.plot(
            [],
            [],
            ls="--",
            color=STYLE[cond]["color"],
            ms=STYLE[cond]["ms"],
            label=STYLE[cond]["name"],
            **marker_kw(cond),
        )
    legend_ax.legend(loc="upper right", frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(
        "Loss-frontier forecast on each evaluation set (L = A·C^−β, projected to 1e27 FLOPs)",
        color=INK,
        fontsize=13,
        x=0.01,
        ha="left",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out / "frontier_forecast_all_evals.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return per_metric


def optimal_tokens_figure(fits: dict, out: Path) -> dict:
    result = fits["eval/bpb"]
    table = minima_table(result)
    budgets = sorted(table["doc_matched"])
    fig, ax = new_fig(figsize=(8.5, 5.5))
    style_axes(ax)
    xs_in = np.geomspace(budgets[0], budgets[-1], 60)
    xs_out = np.geomspace(budgets[-1], PREDICT_AT, 30)
    ax.axvspan(budgets[-1], PREDICT_AT * 1.3, color=GRID, alpha=0.6, lw=0)
    predictions = {}
    ends = {}
    for cond in ("sysprompt", "mix50", "doc_matched"):
        s, fit = STYLE[cond], result.scaling_fits[METHODS[cond]]
        ax.plot(xs_in, fit.A * xs_in**fit.alpha, color=s["color"], lw=2, zorder=s["z"])
        ax.plot(xs_out, fit.A * xs_out**fit.alpha, color=s["color"], lw=2, ls=":", zorder=s["z"])
        scatter(ax, budgets, [table[cond][b].optimal_tokens for b in budgets], cond)
        d_star = fit.A * PREDICT_AT**fit.alpha
        predictions[cond] = {
            "alpha": fit.alpha,
            "A": fit.A,
            "D_star_2e21": d_star,
            "N_star_2e21": PREDICT_AT / (6 * d_star),
        }
        ends[cond] = d_star
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(budgets[0] / 1.5, PREDICT_AT * 45)
    ax.text(
        budgets[-1] * 1.15,
        0.03,
        "delphi law extended to 2e21",
        color=MUTED,
        fontsize=8.5,
        transform=ax.get_xaxis_transform(),
    )
    ax.set_xlabel("Training compute (FLOPs)", color=MUTED)
    ax.set_ylabel("Fitted optimal training tokens D*", color=MUTED)
    ax.set_title("Compute-optimal tokens (delphi D* = A·C^α, headline mix)", color=INK, fontsize=12, loc="left")
    fig.tight_layout()
    spread_labels(ax, PREDICT_AT, ends, fmt=lambda c: f"{STYLE[c]['name']}: α = {predictions[c]['alpha']:.3f}", gap=14)
    fig.savefig(out / "optimal_tokens.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)
    return predictions


# Sequential ramp for compute budget (light = small, dark = large), same in every condition's figure.
BUDGET_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#0d366b"]
CHINCHILLA_MARKS = (1e21, 1e22, 1e23)


def chinchilla_figure(summaries: list[dict], result, cond: str, out: Path) -> None:
    """IsoFLOP curves and the projected compute-optimal frontier on one plot, for one condition.

    Each budget's runs and delphi quadratic fit in log10(tokens), with its fitted minimum; the frontier
    runs through the minima as (D*(C), L*(C)) with delphi's D* = A*C^alpha and L = A*C^-beta through the
    minima (`_fit_loss_vs_x`), dashed past the largest budget, with predicted optima marked.
    """
    method = METHODS[cond]
    metric = "eval/bpb"
    points: dict[float, list[tuple[float, float]]] = {}
    for s in summaries:
        r = summary_to_record(s, metric)
        if r.label == method:
            points.setdefault(r.flops, []).append((r.tokens, r.metric))
    table = minima_table(result)[cond]
    budgets = sorted(points)
    fig, ax = new_fig(figsize=(10, 6.5))
    style_axes(ax)
    for color, b in zip(BUDGET_RAMP, budgets, strict=True):
        pts = sorted(points[b])
        t = np.array([p[0] for p in pts])
        ax.plot(
            t,
            [p[1] for p in pts],
            ls="none",
            marker="o",
            ms=5,
            markerfacecolor=color,
            markeredgecolor=SURFACE,
            markeredgewidth=0.8,
            zorder=3,
        )
        q = result.fit_curves[(method, b)]
        lx = np.linspace(np.log10(t.min()), np.log10(t.max()), 80)
        ax.plot(10**lx, q.a * lx**2 + q.b * lx + q.c, color=color, lw=1.6, zorder=2, label=f"{b:.1e} FLOPs")
        m = table[b]
        ax.plot(
            [m.optimal_tokens],
            [m.loss_at_optimal],
            ls="none",
            marker="D",
            ms=7,
            markerfacecolor=INK,
            markeredgecolor=SURFACE,
            markeredgewidth=1,
            zorder=5,
        )
    fit = result.scaling_fits[method]
    a_l, beta = _fit_loss_vs_x(budgets, [table[b].loss_at_optimal for b in budgets])
    c_in = np.geomspace(budgets[0], budgets[-1], 60)
    c_out = np.geomspace(budgets[-1], CHINCHILLA_MARKS[-1], 60)
    ax.plot(
        fit.A * c_in**fit.alpha, a_l * c_in ** (-beta), color=INK, lw=1.4, zorder=4, label="compute-optimal frontier"
    )
    ax.plot(fit.A * c_out**fit.alpha, a_l * c_out ** (-beta), color=INK, lw=1.4, ls="--", zorder=4, label="projection")
    for c in CHINCHILLA_MARKS:
        d, loss = fit.A * c**fit.alpha, a_l * c ** (-beta)
        ax.plot(
            [d],
            [loss],
            ls="none",
            marker="D",
            ms=7,
            markerfacecolor=SURFACE,
            markeredgecolor=INK,
            markeredgewidth=1.5,
            zorder=5,
        )
        ax.annotate(
            f"{c:.0e} FLOPs\n{d/1e9:.0f}B tok, ~{c/(6*d)/1e9:.1f}B params\nbpb {loss:.3f}",
            (d, loss),
            xytext=(8, 6),
            textcoords="offset points",
            color=INK,
            fontsize=8.5,
        )
    ax.plot([], [], ls="none", marker="D", ms=7, markerfacecolor=INK, markeredgecolor=SURFACE, label="fitted minimum")
    ax.plot(
        [],
        [],
        ls="none",
        marker="D",
        ms=7,
        markerfacecolor=SURFACE,
        markeredgecolor=INK,
        markeredgewidth=1.5,
        label="predicted optimum",
    )
    ax.set_xscale("log")
    ax.set_xlim(right=fit.A * CHINCHILLA_MARKS[-1] ** fit.alpha * 6)
    ax.set_xlabel("Training tokens", color=MUTED)
    ax.set_ylabel("bits/byte (headline mix)", color=MUTED)
    ax.set_title(
        f"{STYLE[cond]['name']}: isoFLOP curves and projected compute-optimal frontier",
        color=INK,
        fontsize=12,
        loc="left",
    )
    ax.legend(loc="upper right", frameon=False, fontsize=8.5, labelcolor=INK, ncol=2)
    fig.text(
        0.01,
        0.005,
        f"Delphi fits: quadratic in log10(tokens) per budget; D* = {fit.A:.3g}·C^{fit.alpha:.3f}; "
        f"L* = {a_l:.3g}·C^-{beta:.4f} (pure power law, no loss floor). Dashed: beyond the largest trained budget.",
        color=MUTED,
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(out / f"chinchilla_{cond}.png", dpi=200, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--results-prefix", default=DEFAULT_RESULTS_PREFIX)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    summaries = [
        s
        for s in load_summaries(a.results_prefix, list(METHODS.values()), "")
        if s.get("plan", {}).get("experiment_tag") == EXPERIMENT_TAG
    ]
    if len(summaries) != 234:
        raise SystemExit(f"expected 234 summaries, found {len(summaries)}")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    fits = delphi_fits(summaries)
    isoflop_figure(summaries, fits["eval/bpb"], out)
    gap_figure(fits, out)
    frontier_figure(fits, out)
    predictions = optimal_tokens_figure(fits, out)
    loss_forecasts = forecast_figure(fits, out)
    for cond in METHODS:
        chinchilla_figure(summaries, fits["eval/bpb"], cond, out)
    summary = {
        metric: {
            "minima": [vars(m) for m in res.minima_records],
            "scaling_fits": {k: v._asdict() for k, v in res.scaling_fits.items()},
        }
        for metric, res in fits.items()
    }
    summary["predictions_2e21_eval_bpb"] = predictions
    summary["loss_power_law_A_beta"] = loss_forecasts
    (out / "delphi_fit.json").write_text(json.dumps(summary, indent=2, default=float))
    for cond, p in predictions.items():
        print(
            f"{STYLE[cond]['name']:22s} alpha {p['alpha']:.3f}  D*(2e21) {p['D_star_2e21']/1e9:.1f}B tok  "
            f"N*(2e21) ~{p['N_star_2e21']/1e9:.2f}B (C/6D*)"
        )
    print(f"wrote 9 figures + delphi_fit.json to {out}")


if __name__ == "__main__":
    main()
