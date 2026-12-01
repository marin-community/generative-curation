# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Did NVIDIA's run decode ``Content-Encoding: br`` records? Release membership of brotli vs other records.

The WARCs that crash warcio's brotli path (their failure logs under ``failures/``) were re-extracted with
``--brotli-shim``, which tags each record whose payload went through it. Within those WARCs, compares the share
of English (lid >= 0.3) extracted records whose WARC-Record-ID is a released organic ``nemotron_id``, brotli
tagged vs untagged. Released brotli records mean NVIDIA decoded them; none, with untagged records released at
the usual rate, means their run lost them. Writes ``{ROOT}/compare/brotli.json``.
"""

import json
import logging
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

from experiments.nemotron_repro.extract import ROOT
from experiments.nemotron_repro.released import read_jsonl

logger = logging.getLogger(__name__)

VARIANT = "s2408"
LANGID_CUTOFF = 0.3


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    fs, root = filesystem_for(ROOT)
    prefix = f"{root}/failures/{VARIANT}/"
    shim_keys = []
    for path in fs.find(prefix):
        with fs.open(path, "r") as f:
            if "brotli.Decompressor" in f.read():
                shim_keys.append(path[len(prefix) : -len(".log")])
    logger.info("%d brotli WARCs: %s", len(shim_keys), shim_keys)

    with ThreadPoolExecutor(16) as pool:
        docs = dict(
            zip(
                shim_keys,
                pool.map(lambda k: read_jsonl(f"{ROOT}/extract/{VARIANT}/{k}/docs.jsonl.gz"), shim_keys),
                strict=True,
            )
        )
        records = dict(
            zip(
                shim_keys,
                pool.map(lambda k: read_jsonl(f"{ROOT}/extract/{VARIANT}/{k}/records.jsonl.gz"), shim_keys),
                strict=True,
            )
        )
        released: set[str] = set()
        shards = sorted(fs.glob(f"{root}/released/organic_all/part-*.jsonl.gz"))
        for rows in pool.map(lambda p: [r["nemotron_id"] for r in read_jsonl(f"gs://{p}")], shards):
            released.update(rows)

    per_warc = {}
    totals: Counter = Counter()
    for key in shim_keys:
        c: Counter = Counter()
        for r in records[key]:
            kind = "brotli" if r.get("brotli") else "plain"
            c[f"{kind}:records"] += 1
            c[f"{kind}:status:{r['status']}"] += 1
            c[f"{kind}:records_released"] += r["warc_record_id"] in released
        for d in docs[key]:
            if d["lid_score"] < LANGID_CUTOFF:
                continue
            kind = "brotli" if d.get("brotli") else "plain"
            c[f"{kind}:english"] += 1
            c[f"{kind}:english_released"] += d["warc_record_id"] in released
        per_warc[key] = dict(sorted(c.items()))
        totals.update(c)
    summary = {
        "warcs": len(shim_keys),
        "released_organic_ids": len(released),
        "totals": dict(sorted(totals.items())),
        "per_warc": per_warc,
    }
    out_fs, out_path = filesystem_for(f"{ROOT}/compare/brotli.json")
    with out_fs.open(out_path, "w") as f:
        f.write(json.dumps(summary, indent=1))
    logger.info("%s", json.dumps(summary["totals"], indent=1))


if __name__ == "__main__":
    main()
