# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Run DCLM's own ``process_single_file`` on one local JSONL file.

Executes inside the pinned DCLM Python 3.10 environment built by ``dclm_runtime``, so it imports
only the standard library and DCLM's ``baselines`` package. Prints one ``RESULT {json}`` line.
"""

import argparse
import gzip
import importlib.machinery
import json
import os
import sys
import time
import types


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dclm-repo", required=True)
    parser.add_argument("--yaml", required=True, help="Pipeline yaml, relative to the DCLM repo root.")
    parser.add_argument("--input-root", required=True)
    parser.add_argument("--relpath", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--source", default="cc")
    parser.add_argument(
        "--record-ids-out",
        help="If set, also write every input record's WARC-Record-ID here, one per line (gzip).",
    )
    args = parser.parse_args()

    if args.record_ids_out:
        with gzip.open(os.path.join(args.input_root, args.relpath), "rt") as src, gzip.open(
            args.record_ids_out, "wt"
        ) as dst:
            for line in src:
                dst.write(json.loads(line)["metadata"]["WARC-Record-ID"] + "\n")

    # DCLM resolves banlists and model files relative to the repo root.
    os.chdir(args.dclm_repo)
    sys.path.insert(0, args.dclm_repo)
    # DCLM's mapper discovery imports every module under baselines/mappers, including the kenlm
    # enricher, which no step used here calls. An inert stub keeps discovery working without kenlm.
    kenlm_stub = types.ModuleType("kenlm")
    kenlm_stub.__spec__ = importlib.machinery.ModuleSpec("kenlm", None)
    sys.modules.setdefault("kenlm", kenlm_stub)

    from baselines.core import process_single_file
    from yaml import safe_load

    with open(args.yaml) as f:
        config = {entry["source"]: entry for entry in safe_load(f)}
    start = time.time()
    output_path, stats_path, pages_in, pages_out = process_single_file(
        config, args.input_root, args.relpath, args.source, args.output_dir, workers=1
    )
    result = {
        "output_path": output_path,
        "stats_path": stats_path,
        "pages_in": pages_in,
        "pages_out": pages_out,
        "secs": time.time() - start,
    }
    print("RESULT " + json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
