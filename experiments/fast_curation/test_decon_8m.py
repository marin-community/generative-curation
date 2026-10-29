# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

import itertools
import random

from experiments.fast_curation.decon_8m import MARK_NGRAM, Scoring, drop_set_source, eval_name, removal_matches
from experiments.fast_curation.decon_v4 import _bloom_hash, _document_overlap_and_matches, _extract_features

LEAK = (
    "A train leaves the station at nine travelling sixty miles per hour while a second train leaves "
    "the opposite station at ten travelling eighty miles per hour toward the first"
)
FILLER = (
    "The community garden opened its new greenhouse this spring with volunteers planting tomatoes "
    "peppers and herbs along the southern wall near the old brick shed"
)
MCQ = "Which planet is largest?\n\nA. Mars\n\nB. Jupiter\n\nC. Venus\n\nD. Mercury\n\nAnswer: B"


def _bloom(*texts: str) -> set[int]:
    return {_bloom_hash(f) for t in texts for f in _extract_features(t, MARK_NGRAM)}


def test_a_lone_matching_short_line_does_not_remove_a_doc_but_a_leaked_passage_does():
    bf = _bloom(LEAK, "2 years ago")

    assert removal_matches(f"Homework help\n\n{LEAK}\n\nPosted 2 years ago", bf, frozenset())
    assert not removal_matches(f"{FILLER}\n\n2 years ago", bf, frozenset())


def test_boilerplate_drop_set_stops_a_match():
    bf = _bloom(LEAK)
    doc = f"Homework help\n\n{LEAK}"

    assert not removal_matches(doc, bf, frozenset(bf))


def test_a_multiple_choice_item_split_into_short_lines_still_matches():
    bf = _bloom(MCQ)

    assert removal_matches(MCQ, bf, frozenset())


def test_every_doc_a_filter_option_removes_is_a_mark_candidate():
    """The mark (full bloom, no drop set, one phrase) must cover each filter configuration."""
    rng = random.Random(0)
    evals = [LEAK, MCQ, "2 years ago", "Lana Del Rey"]
    full = _bloom(*evals)
    hero = _bloom(LEAK, "2 years ago")
    lines = [LEAK, FILLER, "2 years ago", "Lana Del Rey", "A. Mars", "B. Jupiter", MCQ, " ".join(LEAK.split()[:13])]
    docs = ["\n\n".join(rng.sample(lines, k)) for k in (1, 2, 3, 4) for _ in range(40)]
    for bf, doc in itertools.product((full, hero), docs):
        for drop in (frozenset(), frozenset(rng.sample(sorted(bf), len(bf) // 3))):
            if removal_matches(doc, bf, drop):
                assert _document_overlap_and_matches(doc, full, MARK_NGRAM)[1], doc


def test_drop_set_source_groups_cc_news_months():
    assert drop_set_source("CC-NEWS-2024-05") == "CC-NEWS"
    assert drop_set_source("CC-MAIN-2014-35") == "CC-MAIN-2014-35"


def test_eval_name_strips_split_and_record_suffixes():
    assert eval_name("mmlu_abstract_algebra-test-5") == "mmlu_abstract_algebra"
    assert eval_name("aa_lcr-1") == "aa_lcr"
    assert eval_name("hle-66b2c7c9795022550abb176b") == "hle"


LICENSE = (
    "Redistribution and use in source and binary forms, with or without modification, are permitted "
    "provided that the following conditions are met: Redistributions of source code must retain the "
    "above copyright notice, this list of conditions and the following disclaimer."
)


def test_drops_as_misses_keeps_a_mostly_boilerplate_paragraph_that_v4_removes():
    bf = _bloom(LICENSE)
    grams = [_bloom_hash(f) for f in _extract_features(LICENSE, MARK_NGRAM)]
    drop = frozenset(grams[2:])  # all but two of the license's phrases are corpus boilerplate
    doc = f"{FILLER}\n\n{LICENSE}"

    assert removal_matches(doc, bf, drop, Scoring.V4)
    assert not removal_matches(doc, bf, drop, Scoring.DROPS_AS_MISSES)


def test_drops_as_misses_still_removes_a_leaked_passage():
    bf = _bloom(LEAK)

    assert removal_matches(f"Homework help\n\n{LEAK}", bf, frozenset(), Scoring.DROPS_AS_MISSES)


def test_drops_as_misses_removals_are_mark_candidates():
    rng = random.Random(1)
    full = _bloom(LEAK, MCQ, LICENSE)
    lines = [LEAK, FILLER, LICENSE, MCQ, "2 years ago"]
    for k in (1, 2, 3):
        for _ in range(30):
            doc = "\n\n".join(rng.sample(lines, k))
            drop = frozenset(rng.sample(sorted(full), len(full) // 2))
            if removal_matches(doc, full, drop, Scoring.DROPS_AS_MISSES):
                assert _document_overlap_and_matches(doc, full, MARK_NGRAM)[1], doc
