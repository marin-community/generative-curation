# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""One-time copy of reproduction files between buckets (e.g. us-central2 -> us-west4 for the v5e TPU jobs).

Copies every ``*.jsonl.gz`` under ``--src`` whose path contains one of ``--include`` (dump names) to the same
relative path under ``--dst`` with GCS's server-side rewrite (gcsfs ``copy``), so no bytes stream through
this job. Files already at the destination with the source's size are skipped, so a rerun resumes.
"""

import argparse
import logging
from concurrent.futures import ThreadPoolExecutor

from rigging.filesystem.buckets import filesystem_for

logger = logging.getLogger(__name__)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", required=True)
    parser.add_argument("--dst", required=True)
    parser.add_argument("--include", nargs="+", required=True, help="keep source paths containing one of these")
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    src_fs, src_root = filesystem_for(args.src)
    dst_fs, dst_root = filesystem_for(args.dst)
    sources = {
        path: info["size"]
        for path, info in src_fs.find(src_root, detail=True).items()
        if path.endswith(".jsonl.gz") and any(pattern in path for pattern in args.include)
    }
    if not sources:
        raise ValueError(f"no *.jsonl.gz under {args.src} matches {args.include}")
    existing = {path: info["size"] for path, info in dst_fs.find(dst_root, detail=True).items()}
    todo = [(p, f"{dst_root}{p[len(src_root):]}") for p in sorted(sources)]
    todo = [(s, d) for s, d in todo if existing.get(d) != sources[s]]
    logger.info("%d matching files (%.1f GB), %d to copy", len(sources), sum(sources.values()) / 1e9, len(todo))

    def copy(pair: tuple[str, str]) -> int:
        src_fs.copy(*pair)
        return sources[pair[0]]

    copied = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for done, size in enumerate(pool.map(copy, todo), start=1):
            copied += size
            if done % 200 == 0 or done == len(todo):
                logger.info("[%d/%d] %.1f GB", done, len(todo), copied / 1e9)

    dst_fs.invalidate_cache()
    after = {path: info["size"] for path, info in dst_fs.find(dst_root, detail=True).items()}
    missing = [d for s, d in ((s, f"{dst_root}{s[len(src_root):]}") for s in sources) if after.get(d) != sources[s]]
    if missing:
        raise RuntimeError(f"{len(missing)} files missing or size-mismatched after copy, e.g. {missing[:3]}")
    logger.info("verified %d files at %s", len(sources), args.dst)


if __name__ == "__main__":
    main()
