# URL overlap for the paper's Section 5 claim ("our data contains at least X% of the documents in DCLM / FineWeb-Edu"),
# recomputed on the #2351 rerun corpora. Each URL is hashed to 64 bits (exact string, and a normalized form without
# scheme, leading "www.", trailing "/" or fragment); a reference corpus doc counts as covered when its URL hash is in
# the target corpus. Runs as Iris CPU jobs, each reading only its own region's text:
#   dump    <root> <out.npz>                       hashes for every *.jsonl.gz under root (DCLM repro, in us-east1)
#   overlap <out.json> <ref_name=npz|root>... -- <target_name=root>...
# Submitted inline (`python -c "$(cat .cache/gc_rerun/url_overlap.py)" ...`) because .cache/ is not bundled.
import gzip
import hashlib
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from urllib.parse import urlsplit

import fsspec
import numpy as np

URL_RE = re.compile(rb'(?<!\\)"url":\s*"((?:[^"\\]|\\.)*)"')
WORKERS = int(os.environ.get("URL_OVERLAP_WORKERS", "4"))
LINE_LIMIT = int(os.environ.get("URL_OVERLAP_LINE_LIMIT", "0"))  # >0 only for smoke tests


def _h(s: str) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8", "surrogatepass"), digest_size=8).digest(), "little")


def _norm(u: str) -> str:
    s = urlsplit(u.strip())
    host = s.netloc.lower()
    host = host[4:] if host.startswith("www.") else host
    path = s.path.rstrip("/")
    return f"{host}{path}?{s.query}" if s.query else f"{host}{path}"


def file_hashes(path: str) -> tuple[np.ndarray, np.ndarray, int]:
    fs = fsspec.filesystem("gcs")
    exact, norm, missing = [], [], 0
    with fs.open(path, "rb", block_size=16 << 20) as fh, gzip.GzipFile(fileobj=fh) as g:
        for i, line in enumerate(g):
            if LINE_LIMIT and i >= LINE_LIMIT:
                break
            m = URL_RE.search(line)
            url = json.loads(b'"' + m.group(1) + b'"') if m else (json.loads(line).get("url") or "")
            if not url:
                missing += 1
                continue
            exact.append(_h(url))
            norm.append(_h(_norm(url)))
    return np.array(exact, dtype=np.uint64), np.array(norm, dtype=np.uint64), missing


def corpus_hashes(root: str) -> dict[str, np.ndarray]:
    fs = fsspec.filesystem("gcs")
    files = sorted("gs://" + f for f in fs.find(root.removeprefix("gs://")) if f.endswith(".jsonl.gz"))
    assert files, f"no .jsonl.gz under {root}"
    t0 = time.time()
    ex, no, miss = [], [], 0
    with ProcessPoolExecutor(WORKERS) as pool:
        for k, (e, n, m) in enumerate(pool.map(file_hashes, files), 1):
            ex.append(e)
            no.append(n)
            miss += m
            if k % 25 == 0 or k == len(files):
                print(f"  {root}: {k}/{len(files)} files, {sum(map(len, ex)):,} urls, {time.time() - t0:.0f}s", flush=True)
    print(f"  {root}: {miss:,} docs without url", flush=True)
    return {"exact": np.concatenate(ex), "norm": np.concatenate(no)}


def load_npz(path: str) -> dict[str, np.ndarray]:
    deadline = time.time() + 3600  # the DCLM dump job normally finishes long before this point is reached
    fs = fsspec.filesystem("gcs")
    while not fs.exists(path):
        assert time.time() < deadline, f"{path} never appeared"
        time.sleep(60)
    with fs.open(path, "rb") as fh:
        z = np.load(fh)
        return {"exact": z["exact"], "norm": z["norm"]}


def main() -> None:
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "dump":
        root, out = args
        h = corpus_hashes(root)
        with fsspec.filesystem("gcs").open(out, "wb") as fh:
            np.savez(fh, **h)
        print(f"wrote {out}: {len(h['exact']):,} docs", flush=True)
        return
    assert mode == "overlap", mode
    out, rest = args[0], args[1:]
    split = rest.index("--")
    refs = dict(a.split("=", 1) for a in rest[:split])
    targets = dict(a.split("=", 1) for a in rest[split + 1 :])
    tsets = {}
    for name, root in targets.items():
        h = corpus_hashes(root)
        tsets[name] = {k: np.unique(v) for k, v in h.items()}
        print(f"target {name}: {len(h['exact']):,} docs, {len(tsets[name]['exact']):,} unique urls", flush=True)
    result = {}
    for name, src in refs.items():
        h = load_npz(src) if src.endswith(".npz") else corpus_hashes(src)
        for tname, ts in tsets.items():
            row = {"ref_docs": int(len(h["exact"])), "ref_unique_urls": int(len(np.unique(h["exact"])))}
            for k in ("exact", "norm"):
                hit = np.isin(h[k], ts[k], assume_unique=False)
                row[f"{k}_doc_share"] = float(hit.mean())
                u = np.unique(h[k])
                row[f"{k}_unique_url_share"] = float(np.isin(u, ts[k], assume_unique=True).mean())
            result[f"{tname}_contains_{name}"] = row
            print(f"{tname} contains {name}: {json.dumps(row)}", flush=True)
    with fsspec.filesystem("gcs").open(out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
