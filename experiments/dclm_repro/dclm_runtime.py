# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Provision mlfoundations/dclm's own processing code on a worker, pinned for an exact reproduction.

Builds, under a local work directory:

- the DCLM repository at ``DCLM_COMMIT``;
- the assets DCLM's ``setup.py install`` would download, at pinned revisions, checked by SHA-256;
- a Python 3.10 virtualenv (DCLM's recommended version) with ``dclm_requirements.txt``.

``DclmRuntime.run_file`` then runs ``run_dclm_file.py`` (DCLM's ``process_single_file``) in that
environment as a subprocess, so DCLM's dependency pins never touch the Marin environment.
"""

import hashlib
import io
import json
import logging
import shutil
import subprocess
import tarfile
from dataclasses import dataclass
from pathlib import Path

import requests

logger = logging.getLogger(__name__)

DCLM_COMMIT = "361714bdd60bb9b7f4b2d8354cebbf0dec0c329e"
DCLM_TARBALL_URL = f"https://codeload.github.com/mlfoundations/dclm/tar.gz/{DCLM_COMMIT}"
PYTHON_VERSION = "3.10"
REQUIREMENTS = Path(__file__).with_name("dclm_requirements.txt")
RUNNER = Path(__file__).with_name("run_dclm_file.py")

HEURISTICS_YAML = "baselines/baselines_configs/dclm_baseline_refinedweb.yaml"
QUALITY_FILTER_YAML = "baselines/baselines_configs/fasttext_filter.yaml"
# The enricher step of QUALITY_FILTER_YAML alone: scores every page without dropping any.
QUALITY_SCORE_YAML = "baselines/baselines_configs/repro_fasttext_score_only.yaml"
QUALITY_SCORE_KEY = "fasttext_oh_eli5_vs_rw_v2_prob"
QUALITY_SCORE_YAML_CONTENT = f"""- source: cc
  steps:
    - func: classify_fasttext_hq_prob_enricher
      model_filename: fasttext_oh_eli5.bin
      key: {QUALITY_SCORE_KEY}
"""
POOL_LIST = "data/competition_pools/preextracted/400m-1x.txt"
POOL_FILE_COUNT = 10_306

DOWNLOAD_CHUNK = 1 << 20
DOWNLOAD_TIMEOUT = 600


@dataclass(frozen=True)
class Asset:
    url: str
    sha256: str
    relpath: str
    """Destination inside the DCLM repository, where DCLM's code looks for it."""


LID_MODEL = Asset(
    url="https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin",
    sha256="7e69ec5451bc261cc7844e49e4792a85d7f09c06789ec800fc4a44aec362764e",
    relpath="baselines/mappers/enrichers/language_id_enrichment_models/lid.176.bin",
)
DOMAIN_BANLIST = Asset(
    url=(
        "https://huggingface.co/datasets/mlfoundations/refinedweb_banned_domains_curated/resolve/"
        "47404ca843479477b98ed2203545b58839389830/refinedweb_banned_domains_curated.txt"
    ),
    sha256="1b5280dfd9fb4b12c8014d3e8caa3bf7339e11350f302f46322f92f5b06581a3",
    relpath="baselines/mappers/banlists/refinedweb_banned_domains_curated.txt",
)
QUALITY_MODEL = Asset(
    url=(
        "https://huggingface.co/mlfoundations/fasttext-oh-eli5/resolve/"
        "cd8b714a90f2dbcd3b02cf5fc972e5d7c7f4f107/openhermes_reddit_eli5_vs_rw_v2_bigram_200k_train.bin"
    ),
    sha256="f8da53846636ce5ed2836f95e2fffada6aade035e2169af1d6c099bda2674915",
    relpath="baselines/mappers/enrichers/quality_prediction_enrichment_models/fasttext_oh_eli5.bin",
)
HEURISTICS_ASSETS = (LID_MODEL, DOMAIN_BANLIST)


@dataclass(frozen=True)
class FileResult:
    output_path: Path
    stats_path: Path
    pages_in: int
    pages_out: int
    secs: float


@dataclass(frozen=True)
class DclmRuntime:
    repo: Path
    python: Path

    def run_file(
        self,
        yaml: str,
        input_root: Path,
        relpath: str,
        output_dir: Path,
        log_path: Path,
        record_ids_out: Path | None = None,
    ) -> FileResult:
        """Run DCLM's ``process_single_file`` with ``yaml`` on ``input_root/relpath``."""
        command = [
            str(self.python),
            str(RUNNER),
            "--dclm-repo",
            str(self.repo),
            "--yaml",
            yaml,
            "--input-root",
            str(input_root),
            "--relpath",
            relpath,
            "--output-dir",
            str(output_dir),
        ]
        if record_ids_out is not None:
            command += ["--record-ids-out", str(record_ids_out)]
        with open(log_path, "w") as log:
            completed = subprocess.run(command, stdout=subprocess.PIPE, stderr=log, text=True)
        if completed.returncode != 0:
            raise RuntimeError(f"DCLM processing failed for {relpath} (exit {completed.returncode}); see {log_path}")
        result_lines = [line for line in completed.stdout.splitlines() if line.startswith("RESULT ")]
        if len(result_lines) != 1:
            raise RuntimeError(f"DCLM runner printed {len(result_lines)} RESULT lines for {relpath}")
        result = json.loads(result_lines[0][len("RESULT ") :])
        return FileResult(
            output_path=Path(result["output_path"]),
            stats_path=Path(result["stats_path"]),
            pages_in=result["pages_in"],
            pages_out=result["pages_out"],
            secs=result["secs"],
        )

    def pool_relpaths(self) -> list[str]:
        """DCLM-Pool files of the 400M-1x competition pool, as ``crawl=.../<segment>/<name>.jsonl.gz``."""
        prefix = "s3://commoncrawl/contrib/datacomp/DCLM-pool/"
        lines = [line.strip() for line in (self.repo / POOL_LIST).read_text().splitlines() if line.strip()]
        if len(lines) != POOL_FILE_COUNT or len(set(lines)) != POOL_FILE_COUNT:
            raise ValueError(f"expected {POOL_FILE_COUNT} distinct pool files, found {len(lines)}")
        if not all(line.startswith(prefix) for line in lines):
            raise ValueError(f"unexpected pool path prefix in {POOL_LIST}")
        return [line[len(prefix) :] for line in lines]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(DOWNLOAD_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_asset(asset: Asset, repo: Path) -> None:
    destination = repo / asset.relpath
    if destination.exists() and _sha256(destination) == asset.sha256:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".partial")
    logger.info("Downloading %s", asset.url)
    with requests.get(asset.url, stream=True, timeout=DOWNLOAD_TIMEOUT) as response:
        response.raise_for_status()
        with open(partial, "wb") as f:
            for chunk in response.iter_content(DOWNLOAD_CHUNK):
                f.write(chunk)
    actual = _sha256(partial)
    if actual != asset.sha256:
        raise ValueError(f"SHA-256 mismatch for {asset.url}: expected {asset.sha256}, got {actual}")
    partial.rename(destination)


def _fetch_repo(workdir: Path) -> Path:
    repo = workdir / f"dclm-{DCLM_COMMIT}"
    if repo.exists():
        return repo
    logger.info("Downloading DCLM at %s", DCLM_COMMIT)
    response = requests.get(DCLM_TARBALL_URL, timeout=DOWNLOAD_TIMEOUT)
    response.raise_for_status()
    staging = workdir / "dclm-staging"
    shutil.rmtree(staging, ignore_errors=True)
    with tarfile.open(fileobj=io.BytesIO(response.content), mode="r:gz") as tar:
        tar.extractall(staging, filter="data")
    (staging / f"dclm-{DCLM_COMMIT}").rename(repo)
    staging.rmdir()
    return repo


def _build_venv(workdir: Path) -> Path:
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("uv is required to build the DCLM environment")
    venv = workdir / "dclm-venv"
    python = venv / "bin" / "python"
    if not python.exists():
        subprocess.run([uv, "venv", "--no-config", "--python", PYTHON_VERSION, str(venv)], check=True, cwd=workdir)
    # --no-config keeps the Marin repo's [tool.uv] settings (overrides, indexes) out of DCLM's pins.
    subprocess.run(
        [uv, "pip", "install", "--no-config", "--python", str(python), "-r", str(REQUIREMENTS)], check=True, cwd=workdir
    )
    return python


def provision(workdir: Path, assets: tuple[Asset, ...]) -> DclmRuntime:
    """Build the pinned DCLM runtime under ``workdir`` with the given assets in place."""
    workdir.mkdir(parents=True, exist_ok=True)
    repo = _fetch_repo(workdir)
    for asset in assets:
        _fetch_asset(asset, repo)
    (repo / QUALITY_SCORE_YAML).write_text(QUALITY_SCORE_YAML_CONTENT)
    return DclmRuntime(repo=repo, python=_build_venv(workdir))
