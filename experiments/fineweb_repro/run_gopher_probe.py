# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run datatrove's GopherQualityFilter over released FineWeb documents, which FineWeb's own run kept.

Executes inside the pinned environment built by ``fineweb_runtime``. Every released document passed
FineWeb's Gopher quality filter, so any document ``GopherQualityFilter`` (v0.2.0, nltk ``word_tokenize``)
rejects here measures a difference between our setup and theirs. For the alpha-word rule (>= 80% of
words contain a letter) it also reports the ratio under alternative word lists, to locate the difference:
``treebank_whole`` (no punkt sentence split, so only the final period is split off), ``whitespace``
(``str.split``), and ``non_punct_denominator`` (word_tokenize, punctuation-only tokens excluded from the
denominator). Prints one ``RESULT {json}`` line with per-dump counts.
"""

import argparse
import gzip
import json
from collections import Counter, defaultdict

from datatrove.data import Document
from datatrove.pipeline.filters import GopherQualityFilter
from datatrove.utils.text import PUNCTUATION_SET
from nltk.tokenize import TreebankWordTokenizer, word_tokenize

ALPHA_THRESHOLD = 0.8


def alpha_ratio(words: list[str], denominator: int) -> float:
    return sum(any(c.isalpha() for c in w) for w in words) / max(denominator, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True, help="Local released JSONL.gz files.")
    args = parser.parse_args()

    gopher = GopherQualityFilter()
    treebank = TreebankWordTokenizer()
    per_dump: dict[str, Counter] = defaultdict(Counter)
    near_threshold: dict[str, list[float]] = defaultdict(list)
    for path in args.inputs:
        with gzip.open(path, "rt") as f:
            for line in f:
                row = json.loads(line)
                text, dump = row["text"], row["dump"]
                counts = per_dump[dump]
                counts["docs"] += 1
                verdict = gopher.filter(Document(text=text, id=row["id"]))
                if verdict is not True:
                    counts[f"v020_fail:{verdict[1]}"] += 1
                words = word_tokenize(text)
                ratio = alpha_ratio(words, len(words))
                near_threshold[dump].append(ratio)
                non_punct = sum(any(ch not in PUNCTUATION_SET for ch in w) for w in words)
                alternatives = {
                    "word_tokenize": ratio,
                    "treebank_whole": alpha_ratio(t := treebank.tokenize(text), len(t)),
                    "whitespace": alpha_ratio(t := text.split(), len(t)),
                    "non_punct_denominator": alpha_ratio(words, non_punct),
                }
                for name, value in alternatives.items():
                    if value < ALPHA_THRESHOLD:
                        counts[f"alpha_fail:{name}"] += 1
    result = {}
    for dump, counts in sorted(per_dump.items()):
        ratios = sorted(near_threshold[dump])
        quantiles = {q: round(ratios[int(q * (len(ratios) - 1))], 4) for q in (0.001, 0.01, 0.05, 0.1, 0.2, 0.5)}
        result[dump] = {**dict(counts), "word_tokenize_alpha_ratio_quantiles": quantiles}
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
