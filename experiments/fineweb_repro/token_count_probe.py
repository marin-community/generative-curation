# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Diagnostic: what text and counter produced FineWeb's released ``token_count``?

For released documents that a reproduction variant kept, compares the released ``token_count`` with
gpt2 counts (``tokenizers``, as datatrove's ``TokensCounter``) of the released text, of our text, and of
our pre-Gopher checkpoint text (before stages 3-6, so before the C4 filter's line removals), split by
whether our final text and the released text are identical. Writes ``{ROOT}/compare/token_count_probe.json``::

    uv run iris --cluster marin job run --region us-central2 --cpu 4 --memory 16GB \\
        --enable-extra-resources --no-wait --job-name fineweb-repro-token-probe -- \\
        python -m experiments.fineweb_repro.token_count_probe --variant t164_pre133
"""

import argparse
import json
import logging
from collections import Counter

from rigging.filesystem.buckets import filesystem_for
from tokenizers import Tokenizer

from experiments.fineweb_repro.base import ROOT, dump_of, pilot_selection, pre_gopher_url, warc_paths
from experiments.fineweb_repro.compare import _read_jsonl, warc_outcomes
from experiments.fineweb_repro.fineweb_runtime import VARIANTS

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--variant", required=True)
    args = parser.parse_args()

    gpt2 = Tokenizer.from_pretrained("gpt2")
    warcs = pilot_selection(warc_paths())
    result: dict[str, Counter] = {"identical_text": Counter(), "different_text": Counter()}
    deltas: dict[str, Counter] = {"released_text": Counter(), "our_text": Counter()}
    for dump in sorted({dump_of(w) for w in warcs}):
        released = {r["id"]: r for r in _read_jsonl(f"{ROOT}/released/fineweb_cc_pilot/{dump}.jsonl.gz")}
        for warc_path in (w for w in warcs if dump_of(w) == dump):
            pre_c4 = {r["id"]: r["text"] for r in _read_jsonl(pre_gopher_url(VARIANTS[args.variant], warc_path))}
            for doc_id, mine in warc_outcomes(args.variant, warc_path).items():
                rel = released.get(doc_id)
                if rel is None or mine["stage"] != "kept":
                    continue
                group = "identical_text" if mine["text"] == rel["text"] else "different_text"
                released_count = len(gpt2.encode(rel["text"]).ids)
                our_count = len(gpt2.encode(mine["text"]).ids)
                result[group]["docs"] += 1
                result[group]["released_text_matches"] += released_count == rel["token_count"]
                result[group]["our_text_matches"] += our_count == rel["token_count"]
                if doc_id in pre_c4:
                    result[group]["pre_gopher_text_matches"] += (
                        len(gpt2.encode(pre_c4[doc_id]).ids) == rel["token_count"]
                    )
                if group == "identical_text":
                    deltas["released_text"][max(-5, min(5, rel["token_count"] - released_count))] += 1
                deltas["our_text"][max(-5, min(5, rel["token_count"] - our_count))] += 1
    summary = {
        "groups": {k: dict(v) for k, v in result.items()},
        "released_minus_counted_clipped": {k: dict(sorted(v.items())) for k, v in deltas.items()},
    }
    logger.info("%s", json.dumps(summary))
    fs, path = filesystem_for(f"{ROOT}/compare/token_count_probe.json")
    with fs.open(path, "w") as f:
        f.write(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
