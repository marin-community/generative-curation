# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Nemotron-CC's quality ensemble: three classifiers, 20 integer buckets each, maximum, five labels.

Classifiers: NeMo Curator's two FineWeb-style edu regressors (``EDU_CLASSIFIERS``; score = logit clipped to
[0, 5]) and DCLM's fastText OH-ELI5 classifier (score = P(hq)). Each score maps to buckets 0..19 by
``np.digitize`` against 19 thresholds (NVIDIA computed them as byte-weighted 5th..95th percentiles over the
corpus), the ensemble bucket is the maximum, and buckets group into labels (paper Table 2).

fastText input: the release agrees best with DCLM's own preprocessing (newlines to spaces: 91.8% label
agreement on CC-MAIN-2013-20 with that dump's percentiles), not the tutorial's newline deletion (86.1%).
"""

from dataclasses import dataclass

import numpy as np

EDU_CLASSIFIERS = {
    "nemotron": ("nvidia/nemocurator-fineweb-nemotron-4-edu-classifier", "0d30edb76ce68a2ac988d61e38f42ed8fd87f5e1"),
    "mixtral": ("nvidia/nemocurator-fineweb-mixtral-edu-classifier", "2981be5af0e7aab050fc8d6e77154e4cf308a582"),
}
FASTTEXT_REPO = "mlfoundations/fasttext-oh-eli5"
FASTTEXT_FILE = "openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin"
FASTTEXT_REVISION = "ff389863a9a02f1a5b0f6fba464be605a1341045"
CLASSIFIERS = ("nemotron", "mixtral", "fasttext")
LABELS = ("low", "medium-low", "medium", "medium-high", "high")
# Label of each ensemble bucket: High 19, Medium-High 18, Medium 12-17, Medium-Low 7-11, Low 0-6.
LABEL_OF_BUCKET = ("low",) * 7 + ("medium-low",) * 5 + ("medium",) * 6 + ("medium-high", "high")
LABEL_INDEX_OF_BUCKET = np.array([LABELS.index(label) for label in LABEL_OF_BUCKET])
# Buckets whose documents pass through the heuristic (and perplexity) filters.
FILTERED_BUCKETS = range(0, 12)


def fasttext_score(model, text: str) -> float | None:
    """P(hq) for ``text`` with newlines as spaces; None when fastText sees no tokens. Calls the C++
    predictor directly: ``FastText.predict`` fails under numpy 2."""
    predictions = model.f.predict(text.replace("\n", " "), 2, 0.0, "strict")
    if not predictions:
        return None
    return float(dict((label, prob) for prob, label in predictions)["__label__hq"])


def weighted_thresholds(scores: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """NeMo Curator tutorial ``compute_thresholds``: weighted 5..95th percentiles ("inverted_cdf")."""
    order = np.argsort(scores, kind="stable")
    sorted_scores, cumulative = scores[order], np.cumsum(weights[order])
    cumulative = cumulative / cumulative[-1]
    return np.array([sorted_scores[np.searchsorted(cumulative, p / 100.0, side="left")] for p in range(5, 100, 5)])


@dataclass(frozen=True)
class Thresholds:
    """19 thresholds per classifier, ascending."""

    by_classifier: dict[str, list[float]]

    def buckets(self, scores: dict[str, np.ndarray]) -> np.ndarray:
        per_classifier = [np.digitize(scores[c], np.asarray(self.by_classifier[c])) for c in CLASSIFIERS]
        return np.max(np.stack(per_classifier), axis=0)


def labels_of(buckets: np.ndarray) -> np.ndarray:
    return np.asarray(LABEL_OF_BUCKET)[buckets]
