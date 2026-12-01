# Server-side GCS copy of every object under one or more prefixes (GCS rewrite API: no bytes stream through the
# client), THREADS objects at a time. Skips objects whose size already matches; afterwards asserts the destination
# holds exactly the source's (name, size) set for each prefix.
#   python -c "$(cat .cache/gc_rerun/rewrite_prefixes_parallel.py)" THREADS SRC1/ DST1/ [SRC2/ DST2/ ...]
import sys
from concurrent.futures import ThreadPoolExecutor

from google.cloud import storage
from google.cloud.storage.retry import DEFAULT_RETRY

# Rewrites to a fixed destination name are safe to repeat, so retry transient 429/5xx (a 503 killed the first run).
RETRY = DEFAULT_RETRY.with_deadline(1800)


def split(url: str) -> tuple[str, str]:
    assert url.startswith("gs://") and url.endswith("/"), url
    bucket, _, prefix = url[5:].partition("/")
    return bucket, prefix


def copy_one(src: storage.Blob, dst: storage.Blob) -> None:
    token, _, _ = dst.rewrite(src, retry=RETRY)
    while token is not None:
        token, _, _ = dst.rewrite(src, token=token, retry=RETRY)


threads = int(sys.argv[1])
pairs = list(zip(sys.argv[2::2], sys.argv[3::2], strict=True))
client = storage.Client()
for src_url, dst_url in pairs:
    src_bucket, src_prefix = split(src_url)
    dst_bucket_name, dst_prefix = split(dst_url)
    dst_bucket = client.bucket(dst_bucket_name)
    srcs = list(client.list_blobs(src_bucket, prefix=src_prefix))
    want = {dst_prefix + s.name[len(src_prefix) :]: s.size for s in srcs}
    existing = {b.name: b.size for b in client.list_blobs(dst_bucket_name, prefix=dst_prefix)}
    todo = [(s, dst_bucket.blob(dst_prefix + s.name[len(src_prefix) :])) for s in srcs if existing.get(dst_prefix + s.name[len(src_prefix) :]) != s.size]
    print(f"{src_url}: {len(srcs)} objects {sum(want.values())} B; {len(todo)} to copy", flush=True)
    with ThreadPoolExecutor(threads) as pool:
        for i, _ in enumerate(pool.map(lambda t: copy_one(*t), todo), 1):
            if i % 100 == 0 or i == len(todo):
                print(f"  {i}/{len(todo)}", flush=True)
    got = {b.name: b.size for b in client.list_blobs(dst_bucket_name, prefix=dst_prefix)}
    assert got == want, f"{dst_url}: {len(got)} objects {sum(got.values())} B != source {len(want)} objects {sum(want.values())} B"
    print(f"VERIFIED {dst_url}: {len(got)} objects {sum(got.values())} B", flush=True)
print("ALL VERIFIED", flush=True)
