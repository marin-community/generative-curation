# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""The paper's dedup drivers, byte-copied from 38da2431d2 (tag ``paper-dedup-cc-canonical``, 2026-09-18).

Rule ``cc_canonical``: MinHash LSH with 286 permutations, 26 bands x 11 rows, 5-character n-grams, seed 42;
every non-canonical member of a connected component is dropped. The same-named drivers at this tree's
``baseline_collection/`` and ``fast_curation/`` were later extended with the post-paper ``c075`` rule and
hard-pin their Zephyr workers to us-east1, so the paper's corpora are rebuilt with these copies:

* ``dedup_extracted``: GC-LLM and Single-Spec (HQ) trees (was ``experiments/baseline_collection/dedup_extracted.py``)
* ``dedup_resiliparse_warc_scaling``: the Resiliparse trees (was ``experiments/baseline_collection/...``)
* ``dedup``: the GC-Cascade tree (was ``experiments/fast_curation/dedup.py``)

Run them as ``python -m experiments.paper_dedup.<module>`` with the arguments in each module docstring.
The dedup library (``marin.processing.classification.deduplication``) is unchanged between 38da2431d2 and
this tree's base, d3ebceb6bc.
"""
