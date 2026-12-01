# Server-side GCS copy of every object under a prefix (GCS rewrite API: no bytes stream through the client). Run as an
# Iris CPU job in the DESTINATION region. Skips objects whose size already matches; prints a final count/bytes summary.
#   python -c "$(cat .cache/gc_rerun/rewrite_prefix.py)" gs://src-bucket/prefix/ gs://dst-bucket/prefix/
import sys

from google.cloud import storage


def split(url: str) -> tuple[str, str]:
    assert url.startswith("gs://") and url.endswith("/"), url
    bucket, _, prefix = url[5:].partition("/")
    return bucket, prefix


src_url, dst_url = sys.argv[1], sys.argv[2]
client = storage.Client()
src_bucket_name, src_prefix = split(src_url)
dst_bucket_name, dst_prefix = split(dst_url)
src_bucket, dst_bucket = client.bucket(src_bucket_name), client.bucket(dst_bucket_name)
existing = {b.name: b.size for b in client.list_blobs(dst_bucket_name, prefix=dst_prefix)}
n = copied = total = 0
for src in client.list_blobs(src_bucket_name, prefix=src_prefix):
    n += 1
    total += src.size
    name = dst_prefix + src.name[len(src_prefix) :]
    if existing.get(name) == src.size:
        continue
    dst = dst_bucket.blob(name)
    token, _, _ = dst.rewrite(src)
    while token is not None:
        token, done, size = dst.rewrite(src, token=token)
        print(f"  {name}: {done}/{size}", flush=True)
    copied += 1
    print(f"copied {name} ({src.size} B)", flush=True)
dst_objs = {b.name: b.size for b in client.list_blobs(dst_bucket_name, prefix=dst_prefix)}
dst_total = sum(dst_objs.values())
print(f"SUMMARY src {n} objects {total} B; copied {copied}; dst {len(dst_objs)} objects {dst_total} B", flush=True)
assert len(dst_objs) == n and dst_total == total, "destination does not match source"
