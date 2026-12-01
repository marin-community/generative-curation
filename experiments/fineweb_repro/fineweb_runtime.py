# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provision Hugging Face's own FineWeb code (datatrove) on a worker, pinned for an exact reproduction.

FineWeb's processing code is datatrove's ``examples/fineweb.py``, published 2024-04-20 (commit 447c942)
together with the filters it uses. ``DATATROVE_COMMIT`` is v0.2.0 (2024-04-22), the first tag that
contains all of it. datatrove itself is installed without dependencies; its dependencies (v0.2.0's
``pyproject.toml`` core + ``io`` + ``processing`` extras) are resolved with ``uv --exclude-newer`` at a
*snapshot date*, so each environment holds exactly the package versions PyPI served on that day.
That matters because trafilatura's output depends on the versions of lxml, justext, htmldate, and
courlan underneath it, and FineWeb's dumps were processed over several months with unpublished
code; the pilot compares snapshots against the release to find the closest one.

Each environment is a Python 3.10 virtualenv with its own ``HF_HOME`` (datatrove caches lid.176.bin in
``huggingface_hub``'s assets cache) and ``NLTK_DATA`` (``punkt``, which datatrove's word tokenization
needs but never downloads). ``FinewebRuntime.run_warc`` runs ``run_fineweb_warc.py`` in it as a
subprocess, so these pins never touch the Marin environment.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

logger = logging.getLogger(__name__)

DATATROVE_COMMIT = "6d06210c337b6b54dfc48bce44ac32316da84f86"
DATATROVE_URL = f"https://github.com/huggingface/datatrove/archive/{DATATROVE_COMMIT}.tar.gz"
PYTHON_VERSION = "3.10"
RUNNER = Path(__file__).with_name("run_fineweb_warc.py")
# Under the Iris task workdir: host disk, executable. The container's /tmp is a noexec tmpfs charged to
# the task's memory, which cannot hold WARCs or run the libmagic build.
WORKDIR = Path("/app/fineweb_repro_work")

# datatrove v0.2.0 pyproject: core dependencies + the ``io`` and ``processing`` extras, without the
# ``trafilatura>=1.8.0`` and ``datasets>=2.18.0`` floors so older snapshots resolve the versions of their
# day. ``datasets`` also brings ``aiohttp``, which fsspec's HTTP filesystem (datatrove's asset download)
# needs; datatrove itself never declared it.
DATATROVE_DEPENDENCIES = (
    "dill>=0.3.0",
    "fsspec>=2023.12.2",
    "huggingface-hub>=0.17.0",
    "humanize",
    "loguru>=0.7.0",
    "multiprocess",
    "numpy>=1.25.0",
    "tqdm",
    "faust-cchardet",
    "pyarrow",
    "python-magic",
    "warcio",
    "datasets",
    "fasttext-wheel",
    "inscriptis",
    "nltk",
    "tldextract",
    "trafilatura",
    "tokenizers",
    "ftfy",
    "fasteners",
    "xxhash",
)

# WarcReader classifies records without WARC-Identified-Payload-Type (older crawls) with python-magic, so
# libmagic's version decides which of them count as text/html. HF never recorded theirs; 5.41 is Ubuntu
# 22.04 LTS's, the common build in early 2024.
LIBMAGIC_VERSION = "5.41"
LIBMAGIC_URL = f"https://astron.com/pub/file/file-{LIBMAGIC_VERSION}.tar.gz"
LIBMAGIC_SHA256 = (
    "13e532c7b364f7d57e23dfeea3147103150cb90593a57af86c10e4f6e411603f"  # = Ubuntu jammy file_5.41.orig.tar.gz
)

NICE = ("nice", "-n", "19")
# Per-runner address-space cap: a WARC whose extraction balloons (pathological HTML) gets MemoryError,
# which datatrove's extractor catches and drops the document as an error -- as FineWeb's 0.1 s timeout
# would have -- instead of the whole multi-WARC container being OOM-killed. glibc's per-thread arenas
# are capped too, so normal runners stay far below the limit in virtual size.
RUNNER_ADDRESS_SPACE_BYTES = 6 << 30
RUNNER_LIMITS = ("prlimit", f"--as={RUNNER_ADDRESS_SPACE_BYTES}", "--")
RUNNER_ENV = {"MALLOC_ARENA_MAX": "2"}

# Logged at provision time; these decide extraction and filtering output.
_KEY_PACKAGES = {
    "trafilatura",
    "lxml",
    "justext",
    "htmldate",
    "courlan",
    "nltk",
    "tldextract",
    "numpy",
    "fasttext-wheel",
}

LID_MODEL_SHA256 = "7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e"

# Resolves datatrove's own cache path for lid.176.bin, downloads it there, and fetches nltk's punkt.
_PREPARE_ASSETS = """
import json, sys
import nltk
from datatrove.io import cached_asset_path_or_download
from datatrove.pipeline.filters.language_filter import LANGUAGE_ID_MODEL_URL
lid = cached_asset_path_or_download(
    LANGUAGE_ID_MODEL_URL, namespace="filters", subfolder="language_filter", desc="fast-text language identifier model"
)
if not nltk.download("punkt", download_dir=sys.argv[1], quiet=True, raise_on_error=True):
    raise SystemExit("nltk punkt download failed")
print(json.dumps({"lid_model": lid, "lid_model_url": LANGUAGE_ID_MODEL_URL}))
"""


@dataclass(frozen=True)
class GopherFile:
    """A GopherQualityFilter module from another datatrove commit, run in place of v0.2.0's."""

    commit: str
    sha256: str

    @property
    def url(self) -> str:
        return f"https://raw.githubusercontent.com/huggingface/datatrove/{self.commit}/{GOPHER_QUALITY_PATH}"


GOPHER_QUALITY_PATH = "src/datatrove/pipeline/filters/gopher_quality_filter.py"
GOPHER_V020 = "v020"
# datatrove before #133 (2024-03-22) divided the alpha-word rule (>= 80% of words contain a letter) by
# the number of non-punctuation words; #133 switched the denominator to all nltk tokens, which rejects
# 10-15% of the documents FineWeb released (``gopher_probe``). b6cd366 (2024-03-20) is #133's parent.
GOPHER_FILES = {
    "pre133": GopherFile(
        commit="b6cd36696fe4b59ac68b7f51954a7b7b0d72b0bb",
        sha256="d41d4936c4aff19717cd1db0491028a8aa518dd537ac4f3ceb4ce651ba109449",
    )
}


@dataclass(frozen=True)
class Variant:
    name: str
    snapshot: str
    """``uv --exclude-newer`` instant: every dependency at the version PyPI served then."""
    extraction_timeout: float | None
    """datatrove's per-document extraction timeout. ``None`` disables it and logs each document's
    extraction time instead, so the 0.1 s cutoff (hardware-dependent) can be applied afterwards."""
    gopher: str = GOPHER_V020
    """Which GopherQualityFilter: v0.2.0's own, or a ``GOPHER_FILES`` key."""

    @property
    def extraction_key(self) -> tuple[str, float | None]:
        """Variants sharing this key share one extraction; only their filters differ."""
        return self.snapshot, self.extraction_timeout


VARIANTS = {
    v.name: v
    for v in (
        # FineWeb v1.0.0 release day: trafilatura 1.8.1, lxml 5.1.1, htmldate 1.8.1, courlan 1.0.0.
        Variant("t181", "2024-04-21T00:00:00Z", None),
        # The same environment with datatrove's Trafilatura exactly as FineWeb ran it (0.1 s timeout).
        Variant("t181_asis", "2024-04-21T00:00:00Z", 0.1),
        # trafilatura 1.8.0 (lxml 5.1.0); datatrove has required trafilatura>=1.8.0 since 2024-03-20 (#130).
        Variant("t180", "2024-03-28T00:00:00Z", None),
        # trafilatura 1.7.0, htmldate 1.7.0.
        Variant("t170", "2024-03-01T00:00:00Z", None),
        # trafilatura 1.6.4, courlan 0.9.5.
        Variant("t164", "2024-01-20T00:00:00Z", None),
        Variant("t180_pre133", "2024-03-28T00:00:00Z", None, gopher="pre133"),
        Variant("t170_pre133", "2024-03-01T00:00:00Z", None, gopher="pre133"),
        Variant("t164_pre133", "2024-01-20T00:00:00Z", None, gopher="pre133"),
    )
}


@dataclass(frozen=True)
class WarcResult:
    output_dir: Path
    """``shared/`` (stages 1-2, extraction log, pre-Gopher checkpoint) and ``gopher/<name>/`` (stages 3-6)."""
    docs_read: int
    docs_kept: dict[str, int]
    """Kept documents per Gopher version."""
    secs: float


@dataclass(frozen=True)
class FinewebRuntime:
    snapshot: str
    python: Path
    env: dict[str, str]
    provenance: dict
    """Resolved package versions, asset paths and hashes, libmagic version; uploaded with every output."""
    gopher_files: dict[str, Path]
    """Local copies of ``GOPHER_FILES``, checked by SHA-256."""

    def run_warc(
        self,
        warc: Path,
        file_path: str,
        dump: str,
        output_dir: Path,
        extraction_timeout: float | None,
        gophers: tuple[str, ...],
        log_path: Path,
    ) -> WarcResult:
        """Run FineWeb's base processing (``examples/fineweb.py``, first pipeline) on one local WARC.

        Extraction runs once; stages 3-6 run once per Gopher version in ``gophers``.
        """
        command = [
            # Lowest CPU priority: these run on TPU hosts' spare cores, and the Iris worker agent and the host's
            # TPU jobs must always win the CPU (saturated hosts fail health checks and get their slice torn down).
            *RUNNER_LIMITS,
            *NICE,
            str(self.python),
            str(RUNNER),
            "--warc",
            str(warc),
            "--file-path",
            file_path,
            "--dump",
            dump,
            "--output-dir",
            str(output_dir),
        ]
        if extraction_timeout is not None:
            command += ["--extraction-timeout", str(extraction_timeout)]
        for gopher in gophers:
            command += ["--gopher", gopher if gopher == GOPHER_V020 else f"{gopher}={self.gopher_files[gopher]}"]
        with open(log_path, "w") as log:
            completed = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=log, text=True, env={**self.env, **RUNNER_ENV}
            )
        if completed.returncode != 0:
            raise RuntimeError(
                f"FineWeb processing failed for {file_path} (exit {completed.returncode}); see {log_path}"
            )
        result_lines = [line for line in completed.stdout.splitlines() if line.startswith("RESULT ")]
        if len(result_lines) != 1:
            raise RuntimeError(f"runner printed {len(result_lines)} RESULT lines for {file_path}")
        result = json.loads(result_lines[0][len("RESULT ") :])
        return WarcResult(
            output_dir=output_dir, docs_read=result["docs_read"], docs_kept=result["docs_kept"], secs=result["secs"]
        )


def fetch_gopher_files(workdir: Path) -> dict[str, Path]:
    """Download each ``GOPHER_FILES`` module to ``workdir/gopher`` and check its SHA-256."""
    files = {}
    for name, gopher in GOPHER_FILES.items():
        local = workdir / "gopher" / f"gopher_quality_filter_{name}.py"
        if not local.exists() or _sha256(local) != gopher.sha256:
            local.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(local), gopher.url], check=True)
        digest = _sha256(local)
        if digest != gopher.sha256:
            raise ValueError(f"{gopher.url} SHA-256 mismatch: expected {gopher.sha256}, got {digest}")
        files[name] = local
    return files


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _uv() -> str:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to build the FineWeb environment")
    return uv


def build_libmagic(workdir: Path) -> Path:
    """Build ``file``'s libmagic ``LIBMAGIC_VERSION`` (library + compiled magic database) under ``workdir``.

    The worker image ships no libmagic; python-magic loads ``libmagic.so.1`` through ``LD_LIBRARY_PATH``
    and the database through ``MAGIC``. Returns the install prefix.
    """
    prefix = workdir / f"libmagic-{LIBMAGIC_VERSION}"
    if (prefix / "lib" / "libmagic.so.1").exists():
        return prefix
    source = workdir / f"file-{LIBMAGIC_VERSION}"
    tarball = workdir / f"file-{LIBMAGIC_VERSION}.tar.gz"
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(tarball), LIBMAGIC_URL], check=True)
    digest = _sha256(tarball)
    if digest != LIBMAGIC_SHA256:
        raise ValueError(f"{LIBMAGIC_URL} SHA-256 mismatch: expected {LIBMAGIC_SHA256}, got {digest}")
    subprocess.run(["tar", "--no-same-owner", "-xzf", str(tarball), "-C", str(workdir)], check=True)
    subprocess.run(["./configure", f"--prefix={prefix}", "--disable-static", "--quiet"], check=True, cwd=source)
    subprocess.run(["make", "-j8", "--quiet", "install"], check=True, cwd=source)
    return prefix


def _libmagic_version(python: Path, env: dict[str, str]) -> str:
    """WarcReader falls back to python-magic (system libmagic) for records without a payload type."""
    probe = "import magic; print(magic.version() if hasattr(magic, 'version') else 'unknown')"
    return subprocess.run(
        [str(python), "-c", probe], check=True, stdout=subprocess.PIPE, text=True, env=env
    ).stdout.strip()


def build_venv(
    root: Path,
    snapshot: str,
    requirements: tuple[str, ...],
    no_deps: tuple[str, ...] = (),
    resolver_args: tuple[str, ...] = (),
) -> Path:
    """A Python 3.10 virtualenv at ``root/venv`` with ``requirements`` resolved as of ``snapshot``.

    ``no_deps`` requirements (pinned direct URLs) are installed afterwards without dependencies;
    ``resolver_args`` go to that resolution (extra indexes, prerelease policy). Returns the
    environment's interpreter; an existing environment is reused.
    """
    uv = _uv()
    root.mkdir(parents=True, exist_ok=True)
    venv = root / "venv"
    python = venv / "bin" / "python"
    if python.exists():
        return python
    # --no-config keeps the Marin repo's [tool.uv] settings (overrides, indexes) out of these pins.
    subprocess.run([uv, "venv", "--no-config", "--python", PYTHON_VERSION, str(venv)], check=True, cwd=root)
    base = [uv, "pip", "install", "--no-config", "--python", str(python)]
    subprocess.run([*base, "--exclude-newer", snapshot, *resolver_args, *requirements], check=True, cwd=root)
    if no_deps:
        subprocess.run([*base, "--no-deps", *no_deps], check=True, cwd=root)
    return python


def isolated_env(root: Path, **extra: str) -> dict[str, str]:
    """The worker environment with caches under ``root`` and Marin's Python path removed.

    Iris points ``HF_HUB_CACHE`` at a host-wide mount shared by every task on the VM, where other jobs'
    cache maintenance has deleted the classifier's weights mid-run; it overrides ``HF_HOME``, so set both.
    """
    hf_home = root / "hf_home"
    env = {
        **os.environ,
        "HF_HOME": str(hf_home),
        "HF_HUB_CACHE": str(hf_home / "hub"),
        "PYTHONNOUSERSITE": "1",
        **extra,
    }
    env.pop("PYTHONPATH", None)
    return env


def pip_freeze(python: Path) -> list[str]:
    return subprocess.run(
        [_uv(), "pip", "freeze", "--no-config", "--python", str(python)], check=True, stdout=subprocess.PIPE, text=True
    ).stdout.split()


def provision(workdir: Path, snapshot: str) -> FinewebRuntime:
    """Build (or reuse) the pinned datatrove environment for ``snapshot`` under ``workdir``."""
    root = workdir / f"fineweb-{snapshot[:10]}"
    python = build_venv(root, snapshot, DATATROVE_DEPENDENCIES, no_deps=(f"datatrove @ {DATATROVE_URL}",))
    libmagic = build_libmagic(workdir)
    env = isolated_env(
        root,
        NLTK_DATA=str(root / "nltk_data"),
        TLDEXTRACT_CACHE=str(root / "tldextract"),
        LD_LIBRARY_PATH=str(libmagic / "lib"),
        MAGIC=str(libmagic / "share" / "misc" / "magic.mgc"),
    )
    prepared = subprocess.run(
        [str(python), "-c", _PREPARE_ASSETS, env["NLTK_DATA"]], check=True, stdout=subprocess.PIPE, text=True, env=env
    )
    assets = json.loads(prepared.stdout.strip().splitlines()[-1])
    lid_sha = _sha256(Path(assets["lid_model"]))
    if lid_sha != LID_MODEL_SHA256:
        raise ValueError(f"lid.176.bin SHA-256 mismatch: expected {LID_MODEL_SHA256}, got {lid_sha}")
    punkt = Path(env["NLTK_DATA"]) / "tokenizers" / "punkt" / "english.pickle"
    freeze = pip_freeze(python)
    provenance = {
        "datatrove_commit": DATATROVE_COMMIT,
        "snapshot": snapshot,
        "python": subprocess.run([str(python), "-V"], check=True, stdout=subprocess.PIPE, text=True).stdout.strip(),
        "packages": freeze,
        "lid_model_sha256": lid_sha,
        "punkt_english_sha256": _sha256(punkt),
        "libmagic": _libmagic_version(python, env),
        "gopher_files": {name: {"commit": g.commit, "sha256": g.sha256} for name, g in GOPHER_FILES.items()},
    }
    logger.info("FineWeb runtime %s: %s", snapshot, [p for p in freeze if p.split("==")[0] in _KEY_PACKAGES])
    return FinewebRuntime(
        snapshot=snapshot, python=python, env=env, provenance=provenance, gopher_files=fetch_gopher_files(workdir)
    )
