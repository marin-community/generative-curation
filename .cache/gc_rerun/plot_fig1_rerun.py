# Paper Fig 1 (right panel) for the #2351 rerun: min uncheatable val loss vs corpus tokens from the DCLM-400M-1x pool,
# one dot per arm, rendered with the paper script's own `render` (paper code untouched; rerun arms, labels, colors and
# corpus-size annotations are patched in here). Pulls only the rerun arms from W&B into its own points cache, so the
# shared paper W&B cache is not overwritten. GCS summary reads capped at 4 threads (laptop fetch limit).
#   uv run --no-sync python .cache/gc_rerun/plot_fig1_rerun.py [--refresh]
from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import experiments.scaling_law_sweeps.plot_olmixexact_min_bpb_vs_corpus as fig
from experiments.scaling_law_sweeps.plot_olmixexact_uncheatable_by_size import MIX_NAME_REGEX, _join_tokens, _pull_wandb
from experiments.scaling_law_sweeps.plot_olmo_bpb_by_size_10k import DEFAULT_TOKENS_PREFIX, EXCLUDED_RUN_STEMS, _open_gcs

SFX = "_10k_mix_olmixexact_lambda0p01"
DCLM, NEMO, NEMO_ORG, FW = (f"{c}{SFX}" for c in ("dclm_repro", "nemotron_repro_full", "nemotron_repro_org", "fineweb_repro"))
RESILI, GCL, GCC = (f"{c}{SFX}" for c in ("resiliparse_c075", "gc_llm_c075", "gc_cascade_c075"))
# Label text, color. Labels/colors follow the rerun conventions (memory: feedback_rerun_plot_labels).
ARMS: dict[str, tuple[str, str]] = {
    DCLM: ("DCLM", "#1f77b4"),
    NEMO: ("Nemotron-CC", "#ff7f0e"),
    NEMO_ORG: ("Nemotron-CC (org)", "#fdae6b"),
    FW: ("FineWeb", "#e377c2"),
    RESILI: ("Resiliparse", "#9467bd"),
    GCL: ("GC LLM\n(Ours)", "#74c476"),
    GCC: ("GC Cascade\n(Ours)", "#006d2c"),
}
# Full-corpus sizes in the labels: released corpora (Nemotron-CC organic = its 4.4T non-synthetic share of 6.3T), GC
# Cascade measured on the full 8.58M-WARC pool; GC LLM / Resiliparse projected (project_extractor_tokens.py: 21.2T,
# 64.1T by tokens / 65.3T by chars, unchanged by the rerun's 10k anchors).
RELEASED = {DCLM: 4.0e12, NEMO: 6.3e12, NEMO_ORG: 4.4e12, FW: 15e12, GCC: 17e12}
PROJECTED = {GCL: 21e12, RESILI: 65e12}
CACHE = fig.OUT_DIR / "points_cache_uncheatable_macro_loss_rerun.json"


def _scan() -> list[dict]:
    rows = [r for r in _join_tokens(_pull_wandb(MIX_NAME_REGEX, display=ARMS)) if r["stem"] not in EXCLUDED_RUN_STEMS]

    def loss(row: dict) -> dict | None:
        with _open_gcs(DEFAULT_TOKENS_PREFIX + row["stem"] + ".json") as fh:
            value = (json.load(fh).get("eval") or {}).get(fig.UNCHEATABLE_LOSS_KEY)
        if value is None:
            logging.warning("no %s for %s", fig.UNCHEATABLE_LOSS_KEY, row["stem"])
            return None
        return {"method": row["method"], "dim": row["dim"], "value": float(value), "stem": row["stem"]}

    with ThreadPoolExecutor(max_workers=4) as ex:
        return [p for p in ex.map(loss, rows) if p is not None]


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="Re-pull W&B + GCS summaries instead of the local cache.")
    args = ap.parse_args()
    if args.refresh or not CACHE.exists():
        points = _scan()
        CACHE.write_text(json.dumps(points, indent=0))
    points = json.loads(CACHE.read_text())
    for m, (label, _) in ARMS.items():
        dims = sorted({p["dim"] for p in points if p["method"] == m})
        n = sum(p["method"] == m for p in points)
        print(f"{label.splitlines()[0]:<20} runs={n:>2} dims={dims}")

    fig.METHOD_DISPLAY.update({m: (label, color) for m, (label, color) in ARMS.items()})
    fig.RELEASED_TOKENS.update(RELEASED)
    fig.PROJECTED_TOKENS.update(PROJECTED)
    fig.PREFER_LEFT_LABEL.update({RESILI, GCL})
    relabel = {m: label for m, (label, _) in ARMS.items()}
    seven = (DCLM, NEMO, NEMO_ORG, FW, RESILI, GCL, GCC)
    six = tuple(m for m in seven if m != NEMO_ORG)
    for methods, suffix in ((seven, "_rerun7"), (six, "_rerun6")):
        v = fig.Variant(
            "uncheatable_macro_loss",
            suffix,
            methods=methods,
            linear_x=True,
            xmax=fig.LINEAR_XMAX,
            label_above=frozenset({RESILI}),
        )
        fig.render(v, points, set(fig.DEFAULT_DIMS), relabel)


if __name__ == "__main__":
    main()
