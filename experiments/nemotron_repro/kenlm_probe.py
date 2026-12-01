# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Perplexity of documents under the Nemotron-CC tutorial's KenLM model (edugp/kenlm, Wikipedia English).

The paper filters low-quality splits with "a KenLM model trained on Wikipedia and books" at an unstated
threshold; NVIDIA's tutorial uses edugp's Wikipedia model. On CC-MAIN-2013-20 the release shows the cap:
released Low documents reach at most 3,329 and Medium-Low 4,913 (3 of 51,390 above 3,500), while
heuristic-passing Medium documents run past 10,000; every released High document with synthetic data is
at or under 3,500. ``PERPLEXITY_CAP`` is that cap.

Builds a Python 3.10 environment with kenlm and sentencepiece and runs
``kenlm_utility.KenlmModel.get_perplexity`` in ``--workers`` processes, writing ``id, perplexity``: over
one ``--input`` file to ``--output``, or over every ``*.jsonl.gz`` under ``--inputs-prefix`` (sharded) to
the same relative paths under ``--output-prefix``.
"""

import argparse
import gzip
import json
import logging
import subprocess
import tempfile
from pathlib import Path

from rigging.filesystem.buckets import filesystem_for

from experiments.fineweb_repro.fineweb_runtime import NICE, build_venv, isolated_env

logger = logging.getLogger(__name__)

PERPLEXITY_CAP = 3500.0

KENLM_COMMIT = "4cb443e60b7bf2c0ddf3c745378f76cb59e254e5"
REQUIREMENTS = (f"kenlm @ https://github.com/kpu/kenlm/archive/{KENLM_COMMIT}.zip", "sentencepiece", "huggingface_hub")
SNAPSHOT = "2025-03-01T00:00:00Z"
WORKDIR = Path("/app/kenlm_work")
RUNNER = """
import gzip, json, sys
from multiprocessing import Pool
sys.path.insert(0, sys.argv[5])
from huggingface_hub import hf_hub_download
from kenlm_utility import KenlmModel
model_dir = None
def init(d):
    global M
    M = KenlmModel(d, "en")
def score(line):
    r = json.loads(line)
    return json.dumps({"id": r[ID], "perplexity": M.get_perplexity(r["text"], normalize=True)})
ID = sys.argv[3]
d = None
for f in ("en.arpa.bin", "en.sp.model", "en.sp.vocab"):
    path = hf_hub_download("edugp/kenlm", f"wikipedia/{f}")
d = path.rsplit("/", 1)[0]
with gzip.open(sys.argv[1], "rt") as f, gzip.open(sys.argv[2], "wt") as out, Pool(int(sys.argv[4]), init, (d,)) as pool:
    for row in pool.imap(score, f, chunksize=256):
        out.write(row + "\\n")
"""


def score_file(python: Path, env: dict[str, str], source: str, destination: str, id_column: str, workers: int) -> None:
    with tempfile.TemporaryDirectory(dir=WORKDIR) as tmp:
        local_in, local_out = Path(tmp) / "in.jsonl.gz", Path(tmp) / "out.jsonl.gz"
        fs, path = filesystem_for(source)
        fs.get(path, str(local_in))
        runner = Path(tmp) / "runner.py"
        runner.write_text(RUNNER)
        subprocess.run([*NICE, str(python), str(runner), str(local_in), str(local_out), id_column,
                        str(workers), str(Path(__file__).parent)], check=True, env=env)  # fmt: skip
        out_fs, out_path = filesystem_for(destination)
        out_fs.put(str(local_out), out_path)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--input")
    source.add_argument("--inputs-prefix")
    parser.add_argument("--output")
    parser.add_argument("--output-prefix")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--id-column", default="id")
    parser.add_argument("--workers", type=int, required=True)
    args = parser.parse_args()
    root = WORKDIR / "env"
    python = build_venv(root, SNAPSHOT, REQUIREMENTS)
    env = isolated_env(root)
    if args.input:
        score_file(python, env, args.input, args.output, args.id_column, args.workers)
        return
    fs, prefix = filesystem_for(args.inputs_prefix)
    sources = sorted(fs.glob(f"{prefix}/**/*.jsonl.gz"))[args.shard :: args.num_shards]
    out_fs, _ = filesystem_for(args.output_prefix)
    done = 0
    for path in sources:
        relative = path[len(prefix) + 1 :]
        destination = f"{args.output_prefix.rstrip('/')}/{relative}"
        if not out_fs.exists(filesystem_for(destination)[1]):
            score_file(python, env, f"gs://{path}", destination, args.id_column, args.workers)
        done += 1
        if done % 20 == 0 or done == len(sources):
            logger.info("[%d/%d] files scored", done, len(sources))


if __name__ == "__main__":
    main()
