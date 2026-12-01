# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Recover Nemotron-CC's ensemble thresholds from the released quality labels.

NVIDIA computed each classifier's thresholds as byte-weighted percentiles over their whole deduplicated
corpus, which no one outside NVIDIA has. The released organic documents (``released_organic.py``, every
dump of the pool) carry the resulting labels, and a label depends only on whether each classifier's score
clears four thresholds (the bucket edges 6|7, 11|12, 17|18, 18|19). This starts from the byte-weighted
percentiles of the released documents themselves (biased in the lower labels, whose heuristic-failing
documents were removed), then fits those twelve edges by coordinate ascent on label agreement over a
sample, and reports agreement on held-out documents. Intermediate thresholds keep their percentile values,
clipped to stay ascending.

Writes ``{ROOT}/calibration/thresholds.json``: ``percentile`` and ``fitted`` thresholds, and agreements.
"""

import argparse
import gzip
import json
import logging
from concurrent.futures import ThreadPoolExecutor

import fasttext
import numpy as np
from huggingface_hub import hf_hub_download
from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.substring import eighth_of
from experiments.nemotron_repro.quality import (
    CLASSIFIERS,
    FASTTEXT_FILE,
    FASTTEXT_REPO,
    FASTTEXT_REVISION,
    LABEL_INDEX_OF_BUCKET,
    LABELS,
    Thresholds,
    fasttext_score,
    weighted_thresholds,
)

logger = logging.getLogger(__name__)

# Index into the 19 thresholds of each label edge: buckets 0..6 | 7.., 0..11 | 12.., 0..17 | 18, 18 | 19.
EDGES = (6, 11, 17, 18)
CANDIDATES = 400


def read_rows(url: str) -> list[dict]:
    fs, path = filesystem_for(url)
    with fs.open(path, "rb") as f, gzip.open(f, "rt", encoding="utf-8") as g:
        return [json.loads(line) for line in g]


def load(edu_prefix: str) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    """Scores per classifier, byte lengths, label indices and dumps of every released organic document."""
    # Shards scored by both edu classifiers (a sample spread over every dump suffices).
    fs, _ = filesystem_for(edu_prefix)
    scored = [
        {p.rsplit("/", 1)[1].removesuffix(".scores.jsonl.gz") for p in fs.glob(f"{filesystem_for(edu_prefix)[1]}/{name}/part-*.scores.jsonl.gz")}
        for name in ("nemotron", "mixtral")
    ]
    parts = sorted(scored[0] & scored[1])
    logger.info("%d scored shards", len(parts))
    model = fasttext.load_model(hf_hub_download(FASTTEXT_REPO, FASTTEXT_FILE, revision=FASTTEXT_REVISION))

    def part_rows(part: str) -> list[tuple]:
        docs = read_rows(f"{ROOT}/released/organic_all/{part}.jsonl.gz")
        edu = {
            name: {r["nemotron_id"]: r["score"] for r in read_rows(f"{edu_prefix}/{name}/{part}.scores.jsonl.gz")}
            for name in ("nemotron", "mixtral")
        }
        rows = []
        for d in docs:
            ft = fasttext_score(model, d["text"])
            if ft is None:
                continue
            rows.append((edu["nemotron"][d["nemotron_id"]], edu["mixtral"][d["nemotron_id"]], ft,
                         len(d["text"].encode("utf-8")), LABELS.index(d["quality"]), d["dump"]))  # fmt: skip
        return rows

    with ThreadPoolExecutor(8) as pool:
        rows = [r for part in pool.map(part_rows, parts) for r in part]
    columns = list(zip(*rows, strict=True))
    scores = {
        "nemotron": np.clip(np.asarray(columns[0]), 0, 5),
        "mixtral": np.clip(np.asarray(columns[1]), 0, 5),
        "fasttext": np.asarray(columns[2]),
    }
    return scores, np.asarray(columns[3], dtype=np.float64), np.asarray(columns[4]), np.asarray(columns[5])


def label_index(thresholds: dict[str, np.ndarray], scores: dict[str, np.ndarray]) -> np.ndarray:
    buckets = Thresholds({c: list(t) for c, t in thresholds.items()}).buckets(scores)
    return LABEL_INDEX_OF_BUCKET[buckets]


def edge_levels(edges: dict[str, np.ndarray], scores: dict[str, np.ndarray]) -> np.ndarray:
    """Label index from the four edges only (equivalent to full bucketing for labels)."""
    level = np.zeros(len(next(iter(scores.values()))), dtype=np.int64)
    for c in CLASSIFIERS:
        level = np.maximum(level, np.searchsorted(edges[c], scores[c], side="right"))
    return level


def fit_edges(start: dict[str, np.ndarray], scores: dict[str, np.ndarray], target: np.ndarray) -> dict[str, np.ndarray]:
    edges = {c: np.array([start[c][i] for i in EDGES]) for c in CLASSIFIERS}
    best = (edge_levels(edges, scores) == target).mean()
    for sweep in range(3):
        for c in CLASSIFIERS:
            candidates = np.quantile(scores[c], np.linspace(0.05, 0.999, CANDIDATES))
            for k in range(len(EDGES)):
                lo = edges[c][k - 1] if k > 0 else -np.inf
                hi = edges[c][k + 1] if k + 1 < len(EDGES) else np.inf
                for value in candidates[(candidates >= lo) & (candidates <= hi)]:
                    trial = {**edges, c: edges[c].copy()}
                    trial[c][k] = value
                    agreement = (edge_levels(trial, scores) == target).mean()
                    if agreement > best:
                        best, edges = agreement, trial
        logger.info("sweep %d: agreement %.4f", sweep, best)
    return edges


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--edu-prefix", default=f"{ROOT}/classify/released_organic")
    parser.add_argument("--fit-docs", type=int, default=400_000)
    parser.add_argument(
        "--per-group",
        action="store_true",
        help="Also fit thresholds separately per dump and per substring-dedup eighth (tests whether NVIDIA "
        "computed them per snapshot rather than globally); writes thresholds_by_group.json.",
    )
    args = parser.parse_args()

    scores, weights, target, dumps = load(args.edu_prefix)
    n = len(target)
    logger.info("%d released organic documents", n)
    percentile = {c: weighted_thresholds(scores[c], weights) for c in CLASSIFIERS}
    rng = np.random.default_rng(0)
    order = rng.permutation(n)
    fit, held = order[: args.fit_docs], order[args.fit_docs :]
    edges = fit_edges(percentile, {c: s[fit] for c, s in scores.items()}, target[fit])
    fitted = {}
    for c in CLASSIFIERS:
        t = percentile[c].copy()
        for k, i in enumerate(EDGES):
            t[i] = edges[c][k]
        fitted[c] = np.maximum.accumulate(t)  # keep ascending around the moved edges

    def agreement(thresholds: dict[str, np.ndarray], idx: np.ndarray) -> float:
        return float((label_index(thresholds, {c: s[idx] for c, s in scores.items()}) == target[idx]).mean())

    per_dump = {
        d: agreement(fitted, np.flatnonzero(dumps == d)) for d in sorted(set(dumps.tolist()))
    }
    result = {
        "documents": n,
        "percentile": {c: t.tolist() for c, t in percentile.items()},
        "fitted": {c: t.tolist() for c, t in fitted.items()},
        "agreement_percentile_heldout": agreement(percentile, held),
        "agreement_fitted_heldout": agreement(fitted, held),
        "agreement_fitted_by_dump": per_dump,
    }
    fs, path = filesystem_for(f"{ROOT}/calibration/thresholds.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(result, indent=1))
    if args.per_group:
        groups = {f"dump:{d}": dumps == d for d in sorted(set(dumps.tolist()))}
        eighths = np.array([eighth_of(d) for d in dumps])
        groups |= {f"eighth:{e}": eighths == e for e in sorted(set(eighths.tolist()))}
        by_group = {}
        for name, mask in groups.items():
            idx = rng.permutation(np.flatnonzero(mask))
            if len(idx) < 20_000:
                continue
            cut = int(len(idx) * 0.7)
            fit_idx, held_idx = idx[:cut], idx[cut:]
            group_percentile = {c: weighted_thresholds(scores[c][idx], weights[idx]) for c in CLASSIFIERS}
            group_edges = fit_edges(group_percentile, {c: s[fit_idx] for c, s in scores.items()}, target[fit_idx])
            group_fitted = {}
            for c in CLASSIFIERS:
                t = group_percentile[c].copy()
                for k, i in enumerate(EDGES):
                    t[i] = group_edges[c][k]
                group_fitted[c] = np.maximum.accumulate(t)
            by_group[name] = {
                "documents": int(len(idx)),
                "agreement_group_fitted_heldout": agreement(group_fitted, held_idx),
                "agreement_global_fitted_heldout": agreement(fitted, held_idx),
                "fitted": {c: t.tolist() for c, t in group_fitted.items()},
            }
            logger.info("%s: group %.4f vs global %.4f", name, by_group[name]["agreement_group_fitted_heldout"], by_group[name]["agreement_global_fitted_heldout"])
        fs, path = filesystem_for(f"{ROOT}/calibration/thresholds_by_group.json")
        with fs.open(path, "w") as f:
            f.write(json.dumps(by_group, indent=1))
    logger.info("agreement: percentile %.4f, fitted %.4f (held out)", result["agreement_percentile_heldout"], result["agreement_fitted_heldout"])


if __name__ == "__main__":
    main()
