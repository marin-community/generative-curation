# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provision NVIDIA's own Nemotron-CC extraction code (NeMo Curator) on a worker, pinned for a reproduction.

Nemotron-CC (arXiv 2412.02595) extracted text with NeMo Curator's ``CommonCrawlWARCExtractor`` and
``JusTextExtractor`` (pycld2 picks the jusText stoplist), kept English with ``FastTextLangId``
(lid.176, score >= 0.3), and its later stages use NeMo Curator's heuristic filters. Its snapshots end at
CC-MAIN-2024-30, so it ran in the second half of 2024: ``NEMO_CURATOR_COMMIT`` is v0.4.1 (2024-10-03),
whose extraction code is unchanged since 2024-07-01 except for Thai.

NeMo Curator imports Dask/cuDF at package level, so instead of installing it we assemble the modules we
need, byte-for-byte from that commit (SHA-256 pinned), into a ``nemo_curator`` package with empty
``__init__`` files and inert stand-ins for the Dask plumbing ``commoncrawl.py`` imports but this
reproduction never calls. Their dependencies (jusText, lxml, pycld2, charset-normalizer, warcio, ftfy,
fastText) are resolved with ``uv --exclude-newer`` at a *snapshot date*, in a Python 3.10 virtualenv
(``fineweb_runtime.build_venv``), so each environment holds the versions PyPI served that day.
"""

import hashlib
import json
import logging
import os
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from experiments.fineweb_repro.fineweb_runtime import (
    LID_MODEL_SHA256,
    NICE,
    RUNNER_ENV,
    RUNNER_LIMITS,
    build_venv,
    isolated_env,
    pip_freeze,
)

logger = logging.getLogger(__name__)

NEMO_CURATOR_COMMIT = "04cca838a2a7ea1d3b170d4f27a47d5c0c04104a"  # v0.4.1
NEMO_CURATOR_RAW = f"https://raw.githubusercontent.com/NVIDIA-NeMo/Curator/{NEMO_CURATOR_COMMIT}"
# Upstream modules copied verbatim into the assembled package.
NEMO_CURATOR_FILES = {
    "nemo_curator/download/commoncrawl.py": "afa1c81f45d0f4866cb121a829709357d2e579fd13ea014bfc7df2fb95860ed7",
    "nemo_curator/filters/doc_filter.py": "f53db20b4175fa0ec1f66ef7fc1a4f56ba995c7de849578f41d728582e546a4e",
    "nemo_curator/filters/heuristic_filter.py": "6c10717d500b5c17591a650608d8cf97fc51392c9b60dccbf82b7b9cb1c799df",
    "nemo_curator/utils/constants.py": "4b3af845317c8451644eacf976187f21b4d17997c15c52e5872a2482043f6ef2",
    "nemo_curator/utils/text_utils.py": "38c15ab5e117103b65b08ad9a2fec9ffa097608d343340007d7b3f9bec3188cd",
}
# ``commoncrawl.py`` imports these for its download orchestration (Dask), which is not used here.
_STUBS = {
    "nemo_curator/__init__.py": "",
    "nemo_curator/download/__init__.py": "",
    "nemo_curator/filters/__init__.py": "",
    "nemo_curator/utils/__init__.py": "",
    "nemo_curator/datasets/__init__.py": "DocumentDataset = None\n",
    "nemo_curator/download/doc_builder.py": (
        "class DocumentDownloader:\n    def __init__(self):\n        pass\n\n\n"
        "class DocumentIterator:\n    def __init__(self):\n        pass\n\n\n"
        "class DocumentExtractor:\n    def __init__(self):\n        pass\n\n\n"
        "download_and_extract = None\n"
    ),
    "nemo_curator/utils/download_utils.py": "get_common_crawl_urls = None\n",
    "nemo_curator/utils/file_utils.py": "expand_outdir_and_mkdir = None\n",
}

PYTHON_RUNNER = Path(__file__).with_name("run_extract_warc.py")
WORKDIR = Path("/app/nemotron_repro_work")
LID_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"

# NeMo Curator's extraction stack. fastText's predict code is the same C++ in every release; fasttext-wheel is its
# prebuilt distribution (the ``fasttext`` sdist before 0.9.3 no longer builds). numpy<2: fastText calls
# np.array(copy=False), which numpy 2 rejects; 2024 NeMo containers shipped numpy 1.x. resiliparse is imported
# (not used) by commoncrawl.py and brings Google's brotli, which warcio 1.7.4 cannot drive (see
# run_extract_warc --brotli-shim).
EXTRACTION_REQUIREMENTS = (
    "justext",
    "lxml",
    "pycld2",
    "charset-normalizer",
    "warcio",
    "resiliparse",
    "ftfy",
    "fasttext-wheel",
    "regex",
    "numpy<2",
)
_KEY_PACKAGES = {
    "justext",
    "lxml",
    "lxml-html-clean",
    "pycld2",
    "charset-normalizer",
    "warcio",
    "ftfy",
    "fasttext-wheel",
}


@dataclass(frozen=True)
class Variant:
    name: str
    snapshot: str
    """``uv --exclude-newer`` instant for the extraction dependencies."""


VARIANTS = {
    v.name: v
    for v in (
        # After NeMo Curator v0.4.0 (2024-08-14) shipped, before CC-MAIN-2024-33 existed in CC's index:
        # jusText 3.0.1, lxml 5.2.2 (+ lxml-html-clean), ftfy 6.2.0, fastText 0.9.3.
        Variant("s2408", "2024-08-01T00:00:00Z"),
        # jusText 3.0.0, lxml 5.1.0 (html.clean still bundled), ftfy 6.1.3.
        Variant("s2403", "2024-03-01T00:00:00Z"),
    )
}


@dataclass(frozen=True)
class NemotronRuntime:
    variant: Variant
    python: Path
    env: dict[str, str]
    lid_model: Path
    provenance: dict

    def run_warc(self, warc: Path, warc_path: str, output_dir: Path, log_path: Path, brotli_shim: bool = False) -> dict:
        """Extract one local WARC with NeMo Curator's code; returns the runner's summary."""
        command = [
            *RUNNER_LIMITS,
            *NICE,
            str(self.python),
            str(PYTHON_RUNNER),
            "--warc",
            str(warc),
            "--warc-path",
            warc_path,
            "--lid-model",
            str(self.lid_model),
            "--output-dir",
            str(output_dir),
            *(["--brotli-shim"] if brotli_shim else []),
        ]
        with open(log_path, "w") as log:
            completed = subprocess.run(
                command, stdout=subprocess.PIPE, stderr=log, text=True, env={**self.env, **RUNNER_ENV}
            )
        if completed.returncode != 0:
            raise RuntimeError(f"extraction failed for {warc_path} (exit {completed.returncode}); see {log_path}")
        results = [line for line in completed.stdout.splitlines() if line.startswith("RESULT ")]
        if len(results) != 1:
            raise RuntimeError(f"runner printed {len(results)} RESULT lines for {warc_path}")
        return json.loads(results[0][len("RESULT ") :])


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch(url: str, destination: Path, sha256: str) -> None:
    if destination.exists() and _sha256(destination) == sha256:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Download beside the destination and rename, so a concurrent reader never sees a partial file.
    partial = destination.with_name(f"{destination.name}.{os.getpid()}.partial")
    subprocess.run(["curl", "-sSfL", "--retry", "5", "-o", str(partial), url], check=True)
    digest = _sha256(partial)
    if digest != sha256:
        raise ValueError(f"{url} SHA-256 mismatch: expected {sha256}, got {digest}")
    partial.rename(destination)


def assemble_nemo_curator(root: Path) -> Path:
    """The pinned NeMo Curator modules as an importable ``nemo_curator`` package under ``root``."""
    for relative, sha256 in NEMO_CURATOR_FILES.items():
        _fetch(f"{NEMO_CURATOR_RAW}/{relative}", root / relative, sha256)
    for relative, content in _STUBS.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    return root


def fetch_lid_model(workdir: Path) -> Path:
    path = workdir / "lid.176.bin"
    _fetch(LID_MODEL_URL, path, LID_MODEL_SHA256)
    return path


def provision(workdir: Path, variant: Variant) -> NemotronRuntime:
    """Build (or reuse) the pinned extraction environment for ``variant`` under ``workdir``."""
    root = workdir / f"nemotron-{variant.name}"
    # pycld2 0.41 (2020, sdist only) narrows int constants into uint8 tables, a warning in the compilers of its
    # day and an error in today's GCC; -Wno-narrowing restores the old build (same values, same tables).
    os.environ["CFLAGS"] = os.environ["CXXFLAGS"] = "-Wno-narrowing"
    built = root / ".complete"
    if not built.exists():
        # build_venv reuses any existing interpreter, so a half-built environment must not survive.
        shutil.rmtree(root, ignore_errors=True)
    python = build_venv(root, variant.snapshot, EXTRACTION_REQUIREMENTS)
    built.touch()
    package_root = assemble_nemo_curator(workdir / "nemo_curator_src")
    # isolated_env drops the Marin PYTHONPATH, so the assembled package is added afterwards.
    env = {**isolated_env(root), "PYTHONPATH": str(package_root)}
    lid_model = fetch_lid_model(workdir)
    freeze = pip_freeze(python)
    provenance = {
        "variant": variant.name,
        "snapshot": variant.snapshot,
        "nemo_curator_commit": NEMO_CURATOR_COMMIT,
        "nemo_curator_files": NEMO_CURATOR_FILES,
        "python": subprocess.run([str(python), "-V"], check=True, stdout=subprocess.PIPE, text=True).stdout.strip(),
        "packages": freeze,
        "lid_model_sha256": LID_MODEL_SHA256,
    }
    logger.info("Nemotron runtime %s: %s", variant.name, [p for p in freeze if p.split("==")[0] in _KEY_PACKAGES])
    return NemotronRuntime(variant=variant, python=python, env=env, lid_model=lid_model, provenance=provenance)
