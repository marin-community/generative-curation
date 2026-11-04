# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Eager-execution shim for the removed ``marin.execution.executor`` (gencur/paper-asrun compat patch).

Upstream deleted the Executor in f7f5535c39 (it reached this fork on 2026-08-13 in a16e729d34), but the
paper's corpus pipelines, tokenizers and SFT configs still import it. This module restores the API those
scripts use (``ExecutorStep``, ``InputName``, ``this_output_path``, ``versioned``, ``ensure_versioned``,
``output_path_of``, ``unwrap_versioned_value``, ``executor_main``) on top of this tree's ``StepRunner``.

Versioning is the fork's as-run Executor (8ae0230922, used until 2026-08-13): a step's output path is
``{prefix}/{name}-{md5(version)[:6]}`` over its name, its ``versioned`` config values and its dependencies'
versions, so a re-run computes the paper's paths. ``executor_main`` runs eagerly when called: it computes
every version, writes the ``.executor_info`` files, and hands the steps to ``StepRunner`` (status files,
locks, Fray dispatch of ``@remote`` steps).

Not restored: the as-run Executor's region inference from bucket locations and TPU variants. Instead a
``@remote`` step inherits the coordinator's Iris region, and every ``gs://marin-*`` path in its config must
be in that region (cross-region reads raise).
"""

import copy
import dataclasses
import hashlib
import inspect
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, fields, is_dataclass, replace
from datetime import datetime
from typing import Any, Generic, TypeVar

import draccus
from iris.cluster.client.job_info import get_job_info
from rigging.filesystem import StoragePath, marin_prefix, open_url, region_from_prefix
from rigging.log_setup import configure_logging

from marin.execution.remote import RemoteCallable
from marin.execution.step_runner import StepRunner
from marin.execution.step_spec import StepSpec, _is_relative_path
from marin.execution.step_status import STATUS_SUCCESS, StatusFile, worker_id
from marin.utilities.json_encoder import CustomJsonEncoder

logger = logging.getLogger(__name__)

ConfigT = TypeVar("ConfigT", covariant=True)
T_co = TypeVar("T_co", covariant=True)
ExecutorFunction = Callable | None

_MAX_INLINE_DEPTH = 4  # deeper dependency chains enter a version as name-hash, not the nested dict
_MARIN_BUCKET_RE = re.compile(r"gs://marin-[a-z0-9-]+")


@dataclass(frozen=True)
class ExecutorStep(Generic[ConfigT]):
    """A pipeline step: ``fn(config)`` writes ``config``'s output under a path derived from ``name`` and the version.

    ``config`` may hold ``InputName`` (another step's output), ``OutputName`` (this step's output) and
    ``VersionedValue`` (part of the version) placeholders; a bare ``ExecutorStep`` means its output path.
    """

    name: str
    fn: ExecutorFunction
    config: ConfigT
    description: str | None = None
    override_output_path: str | None = None

    def cd(self, name: str) -> "InputName":
        return InputName(self, name=name)

    def __truediv__(self, other: str) -> "InputName":
        return InputName(self, name=other)

    def __hash__(self):
        return hash(id(self))

    def with_output_path(self, output_path: str) -> "ExecutorStep":
        return replace(self, override_output_path=output_path)

    def as_input_name(self) -> "InputName":
        return InputName(step=self, name=None)


@dataclass(frozen=True)
class InputName:
    """A previous ``step``'s output path joined with ``name``; ``step=None`` is a path under the prefix.

    ``block_on_step=False`` makes a pseudo-dependency: it enters the version but is not run or awaited.
    """

    step: ExecutorStep | None
    name: str | None
    block_on_step: bool = True

    def cd(self, name: str) -> "InputName":
        return InputName(self.step, name=os.path.join(self.name, name) if self.name else name)

    def __truediv__(self, other: str) -> "InputName":
        return self.cd(other)

    @staticmethod
    def hardcoded(path: str) -> "InputName":
        return InputName(None, name=path)

    def nonblocking(self) -> "InputName":
        return dataclasses.replace(self, block_on_step=False)


def output_path_of(step: ExecutorStep, name: str | None = None) -> InputName:
    return InputName(step=step, name=name)


@dataclass(frozen=True)
class OutputName:
    """This step's output path joined with ``name``."""

    name: str | None


def this_output_path(name: str | None = None) -> OutputName:
    return OutputName(name=name)


THIS_OUTPUT_PATH = OutputName(None)


@dataclass(frozen=True)
class VersionedValue(Generic[T_co]):
    """A config value that is part of the step's version."""

    value: T_co


def versioned(value: T_co) -> VersionedValue[T_co]:
    if isinstance(value, VersionedValue):
        raise ValueError("Can't nest VersionedValue")
    if isinstance(value, InputName):
        raise ValueError("Can't version an InputName")
    return VersionedValue(value)


def ensure_versioned(value: VersionedValue[T_co] | T_co) -> VersionedValue[T_co]:
    return value if isinstance(value, VersionedValue) else VersionedValue(value)


def unwrap_versioned_value(value: VersionedValue[T_co] | T_co) -> T_co:
    """Strip every ``VersionedValue`` inside dataclasses, dicts, lists and tuples."""

    def recurse(obj: Any):
        if isinstance(obj, VersionedValue):
            return recurse(obj.value)
        if isinstance(obj, OutputName | InputName | ExecutorStep):
            raise ValueError(f"Cannot unwrap VersionedValue containing {type(obj)}: {obj}")
        if is_dataclass(obj):
            return replace(obj, **{f.name: recurse(getattr(obj, f.name)) for f in fields(obj)})
        if isinstance(obj, dict):
            return {k: recurse(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [recurse(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(recurse(x) for x in obj)
        return obj

    return recurse(value)


@dataclass(frozen=True)
class _Dependencies:
    dependencies: list[ExecutorStep]
    pseudo_dependencies: list[ExecutorStep]
    version: dict[str, Any]


def collect_dependencies_and_version(obj: Any) -> _Dependencies:
    """The versioned values of ``obj`` keyed by their field path (``{"a": 1, "b.c": 2}``), and its dependencies.

    A dependency enters the version as ``DEP[i]`` (plus ``/name``); a hardcoded ``InputName`` as its path.
    """
    pseudo_dependencies: list[ExecutorStep] = []
    dependencies: list[ExecutorStep] = []
    version: dict[str, Any] = {}

    def recurse(obj: Any, prefix: str):
        new_prefix = prefix + "." if prefix else ""
        if isinstance(obj, ExecutorStep):
            obj = output_path_of(obj, None)
        if isinstance(obj, VersionedValue):
            version[prefix] = obj.value
        elif isinstance(obj, InputName):
            if obj.step is None:
                version[prefix] = obj.name
                return
            index = len(dependencies) + len(pseudo_dependencies)
            (dependencies if obj.block_on_step else pseudo_dependencies).append(obj.step)
            version[prefix] = f"DEP[{index}]" + ("/" + obj.name if obj.name else "")
        elif is_dataclass(obj):
            for field in fields(obj):
                recurse(getattr(obj, field.name), new_prefix + field.name)
        elif isinstance(obj, list | tuple):
            for i, x in enumerate(obj):
                recurse(x, new_prefix + f"[{i}]")
        elif isinstance(obj, dict):
            for key, x in obj.items():
                if not isinstance(key, str):
                    raise ValueError(f"dict keys must be strs, but got {key} (type: {type(key)})")
                recurse(x, new_prefix + key)

    recurse(obj, "")
    return _Dependencies(dependencies, pseudo_dependencies, version)


def instantiate_config(config: Any, output_path: str, output_paths: dict[ExecutorStep, str], prefix: str) -> Any:
    """``config`` with every placeholder replaced by the path or value it stands for."""

    def join_path(path: str, name: str | None) -> str:
        return os.path.join(path, name) if name else path

    def recurse(obj: Any):
        if obj is None:
            return None
        if isinstance(obj, ExecutorStep):
            obj = output_path_of(obj)
        if isinstance(obj, InputName):
            if obj.step is None:
                return _make_prefix_absolute_path(prefix, obj.name)
            return join_path(output_paths[obj.step], obj.name)
        if isinstance(obj, OutputName):
            return join_path(output_path, obj.name)
        if isinstance(obj, VersionedValue):
            return obj.value
        if is_dataclass(obj):
            return replace(obj, **{f.name: recurse(getattr(obj, f.name)) for f in fields(obj)})
        if isinstance(obj, tuple) and hasattr(obj, "_fields"):
            return type(obj)(*(recurse(x) for x in obj))
        if isinstance(obj, tuple):
            return tuple(recurse(x) for x in obj)
        if isinstance(obj, list):
            return [recurse(x) for x in obj]
        if isinstance(obj, dict):
            return {k: recurse(x) for k, x in obj.items()}
        return obj

    return recurse(config)


def _strings(obj: Any) -> Iterator[str]:
    if isinstance(obj, str):
        yield obj
    elif is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            yield from _strings(getattr(obj, field.name))
    elif isinstance(obj, list | tuple):
        for x in obj:
            yield from _strings(x)
    elif isinstance(obj, dict):
        for x in obj.values():
            yield from _strings(x)


def _pin_to_coordinator_region(step_name: str, remote_fn: RemoteCallable, config: Any, output_path: str):
    """Pin a ``@remote`` step to the coordinator's Iris region; refuse marin buckets of other regions."""
    job_info = get_job_info()
    region = None if job_info is None else job_info.worker_region
    if region is None:
        return remote_fn
    for text in [output_path, *_strings(config)]:
        for bucket in _MARIN_BUCKET_RE.findall(text):
            bucket_region = region_from_prefix(bucket)
            if bucket_region is not None and bucket_region != region:
                raise ValueError(f"step {step_name!r} reads or writes {bucket} from region {region}: cross-region")
    if remote_fn.resources.regions is not None:
        return remote_fn
    return dataclasses.replace(remote_fn, resources=dataclasses.replace(remote_fn.resources, regions=[region]))


def resolve_executor_step(step: ExecutorStep, config: Any, output_path: str, deps: list[StepSpec]) -> StepSpec:
    """The ``StepSpec`` that runs ``step.fn(config)`` (``config`` already instantiated) via ``StepRunner``."""
    remote_fn = step.fn if isinstance(step.fn, RemoteCallable) else None
    if remote_fn is not None:
        remote_fn = _pin_to_coordinator_region(step.name, remote_fn, config, output_path)
    step_fn = remote_fn.fn if remote_fn is not None else step.fn
    assert step_fn is not None, f"Step {step.name} has no callable"

    def resolved_fn(_output_path: str):
        return step_fn(config)

    final_fn: Callable = resolved_fn if remote_fn is None else dataclasses.replace(remote_fn, fn=resolved_fn)
    return StepSpec(name=step.name, deps=deps, override_output_path=output_path, fn=final_fn)


@dataclass(frozen=True)
class ExecutorStepInfo:
    """The JSON-serializable record of one step (``{output_path}/.executor_info``)."""

    name: str
    fn_name: str
    config: Any
    description: str | None
    override_output_path: str | None
    version: dict[str, Any]
    dependencies: list[str]
    output_path: str


@dataclass(frozen=True)
class ExecutorInfo:
    worker_id: str
    git_commit: str | None
    caller_path: str
    created_date: str
    user: str | None
    prefix: str
    description: str | None
    steps: list[ExecutorStepInfo]


class Executor:
    """Computes every step's version and output path, then runs the steps in dependency order."""

    def __init__(self, prefix: str, executor_info_base_path: str, description: str | None = None):
        self.prefix = prefix
        self.executor_info_base_path = executor_info_base_path
        self.description = description
        self.configs: dict[ExecutorStep, Any] = {}
        self.dependencies: dict[ExecutorStep, list[ExecutorStep]] = {}
        self.versions: dict[ExecutorStep, dict[str, Any]] = {}
        self.is_pseudo_dep: dict[ExecutorStep, bool] = {}
        self.version_strs: dict[ExecutorStep, str] = {}
        self.version_str_to_step: dict[str, ExecutorStep] = {}
        self.hashed_versions: dict[ExecutorStep, str] = {}
        self.output_paths: dict[ExecutorStep, str] = {}
        self.steps: list[ExecutorStep] = []
        self.step_infos: list[ExecutorStepInfo] = []
        self.executor_info: ExecutorInfo | None = None
        self.executor_info_path: str | None = None
        self._depth_cache: dict[ExecutorStep, int] = {}

    def run(
        self,
        steps: list[ExecutorStep | InputName],
        *,
        dry_run: bool = False,
        run_only: list[str] | None = None,
        force_run_failed: bool = True,
        max_concurrent: int | None = None,
    ) -> dict[ExecutorStep, str]:
        """Run ``steps`` and their dependencies; ``dry_run`` only logs versions and paths and writes nothing."""
        for step in steps:
            if isinstance(step, InputName):
                step = step.step
            if step is not None:
                self.compute_version(step, is_pseudo_dep=False)
        self._collect_infos()
        if run_only is not None:
            to_run = self._transitive_deps(run_only)
        else:
            to_run = [step for step in self.steps if not self.is_pseudo_dep[step]]
        for step in to_run:
            logger.info("step %s -> %s", step.name, self.output_paths[step])
        if dry_run:
            return self.output_paths
        self.write_infos()
        StepRunner().run(self._resolve_steps(to_run), force_run_failed=force_run_failed, max_concurrent=max_concurrent)
        return self.output_paths

    def _resolve_steps(self, steps: list[ExecutorStep]) -> list[StepSpec]:
        stubs = {
            step: [
                StepSpec(name=dep.name, override_output_path=self.output_paths[dep]) for dep in self.dependencies[step]
            ]
            for step in steps
        }
        specs = {
            step: resolve_executor_step(step, self.configs[step], self.output_paths[step], stubs[step]) for step in steps
        }
        return [
            dataclasses.replace(
                specs[step], deps=[specs[d] for d in self.dependencies[step] if d in specs] or stubs[step]
            )
            for step in steps
        ]

    def _transitive_deps(self, run_only: list[str]) -> list[ExecutorStep]:
        """Steps matching any ``run_only`` regex plus their unfinished dependencies, in topological order."""
        regexes = [re.compile(r) for r in run_only]
        to_run: list[ExecutorStep] = []
        visited: set[ExecutorStep] = set()

        def dfs(step: ExecutorStep):
            if step in visited:
                return
            visited.add(step)
            if StatusFile(self.output_paths[step], worker_id="check").status == STATUS_SUCCESS:
                return
            for dep in self.dependencies[step]:
                dfs(dep)
            to_run.append(step)

        for step in self.steps:
            if any(r.search(step.name) for r in regexes):
                dfs(step)
        return to_run

    def compute_version(self, step: ExecutorStep, is_pseudo_dep: bool) -> None:
        if step in self.versions:
            if not is_pseudo_dep and self.is_pseudo_dep[step]:
                self.is_pseudo_dep[step] = False
            return
        computed = collect_dependencies_and_version(obj=step.config)
        for dep in computed.dependencies:
            self.compute_version(dep, is_pseudo_dep=is_pseudo_dep)
        for dep in computed.pseudo_dependencies:
            self.compute_version(dep, is_pseudo_dep=True)
        version = {
            "name": step.name,
            "config": computed.version,
            "dependencies": [self._dep_version(dep) for dep in computed.dependencies],
        }
        if computed.pseudo_dependencies:
            version["pseudo_dependencies"] = [self._dep_version(dep) for dep in computed.pseudo_dependencies]

        version_str = json.dumps(version, sort_keys=True, cls=CustomJsonEncoder)
        hashed_version = hashlib.md5(version_str.encode()).hexdigest()[:6]
        output_path = os.path.join(self.prefix, step.name + "-" + hashed_version)
        if step.override_output_path is not None:
            override_path = _make_prefix_absolute_path(self.prefix, step.override_output_path)
            if override_path != output_path:
                logger.warning(f"Output path {output_path} doesn't match override {override_path}, using the latter.")
            output_path = override_path

        if version_str not in self.version_str_to_step:
            self.steps.append(step)
            self.version_str_to_step[version_str] = step
        self.configs[step] = instantiate_config(step.config, output_path, self.output_paths, self.prefix)
        self.dependencies[step] = [self.version_str_to_step[self.version_strs[d]] for d in computed.dependencies]
        self.versions[step] = version
        self.version_strs[step] = version_str
        self.hashed_versions[step] = hashed_version
        self.output_paths[step] = output_path
        self.is_pseudo_dep[step] = is_pseudo_dep

    def _dep_depth(self, step: ExecutorStep) -> int:
        if step not in self._depth_cache:
            deps = self.dependencies.get(step, [])
            self._depth_cache[step] = 1 + max(self._dep_depth(d) for d in deps) if deps else 0
        return self._depth_cache[step]

    def _dep_version(self, dep: ExecutorStep) -> dict[str, Any] | str:
        if self._dep_depth(dep) <= _MAX_INLINE_DEPTH:
            return self.versions[dep]
        return f"{dep.name}-{self.hashed_versions[dep]}"

    def _collect_infos(self) -> None:
        self.step_infos = [
            ExecutorStepInfo(
                name=step.name,
                fn_name=_fn_name(step.fn),
                config=self.configs[step],
                description=step.description,
                override_output_path=step.override_output_path,
                version=self.versions[step],
                dependencies=[self.output_paths[dep] for dep in self.dependencies[step]],
                output_path=self.output_paths[step],
            )
            for step in self.steps
        ]
        self.executor_info = ExecutorInfo(
            worker_id=worker_id(),
            git_commit=_git_commit(),
            caller_path=_caller_path(),
            created_date=datetime.now().isoformat(),
            user=subprocess.check_output("whoami", shell=True).strip().decode("utf-8"),
            prefix=self.prefix,
            description=self.description,
            steps=self.step_infos,
        )

    def write_infos(self) -> None:
        """Write ``{output_path}/.executor_info`` per step and ``{base}/{caller}-{hash}.json`` for the run."""
        info = _asdict_without_description(self.executor_info)
        for step_info in info["steps"]:
            step_info.pop("description", None)
        digest = hashlib.md5(json.dumps(info["steps"], sort_keys=True, cls=CustomJsonEncoder).encode()).hexdigest()[:6]
        caller = os.path.basename(self.executor_info.caller_path).replace(".py", "")
        self.executor_info_path = os.path.join(self.executor_info_base_path, f"{caller}-{digest}.json")
        for step, step_info in zip(self.steps, info["steps"], strict=True):
            path = os.path.join(self.output_paths[step], ".executor_info")
            StoragePath(os.path.dirname(path)).mkdirs()
            with open_url(path, "w") as f:
                print(json.dumps(step_info, indent=2, cls=CustomJsonEncoder), file=f)
        StoragePath(os.path.dirname(self.executor_info_path)).mkdirs()
        with open_url(self.executor_info_path, "w") as f:
            print(json.dumps(info, indent=2, cls=CustomJsonEncoder), file=f)
        logger.info("Executor info written to %s", self.executor_info_path)


def _asdict_without_description(obj: Any) -> dict[str, Any]:
    def recurse(value: Any):
        if is_dataclass(value):
            return {f.name: recurse(getattr(value, f.name)) for f in fields(value)}
        if isinstance(value, tuple) and hasattr(value, "_fields"):
            return type(value)(*(recurse(v) for v in value))
        if isinstance(value, list | tuple):
            return type(value)(recurse(v) for v in value)
        if isinstance(value, dict):
            return {recurse(k): recurse(v) for k, v in value.items()}
        return copy.deepcopy(value)

    result = recurse(obj)
    result.pop("description", None)
    return result


def _fn_name(fn: ExecutorFunction) -> str:
    if fn is None:
        return "None"
    if isinstance(fn, RemoteCallable):
        return fn.fn.__name__
    return str(fn)


def _git_commit() -> str | None:
    if not os.path.exists(".git"):
        return None
    return os.popen("git rev-parse HEAD").read().strip()


def _caller_path() -> str:
    for frame_info in reversed(inspect.stack()):
        if not frame_info.filename.startswith("<"):
            return frame_info.filename
    return sys.argv[0]


def _make_prefix_absolute_path(prefix: str, path: str) -> str:
    return os.path.join(prefix, path) if _is_relative_path(path) else path


@dataclass(frozen=True)
class ExecutorMainConfig:
    prefix: str | None = None
    """Prepended to every output path (default: ``MARIN_PREFIX``)."""
    executor_info_base_path: str | None = None
    """Where the run's info JSON goes (default: ``{prefix}/experiments``)."""
    dry_run: bool = False
    force_run_failed: bool = True
    run_only: list[str] | None = None
    """Run only the steps whose names match one of these regexes, plus their dependencies."""
    max_concurrent: int | None = None


@draccus.wrap()
def executor_main(config: ExecutorMainConfig, steps: list[ExecutorStep], description: str | None = None):
    """Entry point of an executor-era script: ``--prefix``, ``--dry_run``, ``--run_only``, ``--max_concurrent``."""
    configure_logging(level=logging.INFO)
    started = time.time()
    prefix = config.prefix or marin_prefix()
    executor = Executor(
        prefix=prefix,
        executor_info_base_path=config.executor_info_base_path or os.path.join(prefix, "experiments"),
        description=description,
    )
    executor.run(
        steps=steps,
        dry_run=config.dry_run,
        run_only=config.run_only,
        force_run_failed=config.force_run_failed,
        max_concurrent=config.max_concurrent,
    )
    logger.info(f"Executor run took {time.time() - started:.2f}s")
