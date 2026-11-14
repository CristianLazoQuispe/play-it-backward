"""YAML configuration, loaded into frozen dataclasses. Missing keys fail loud; unknown keys too.

Machine-specific locations never appear in the configs. They are two environment variables, read
from the process environment or from the repository's `.env` (copy `.env.example`):

    PIB_DATA_ROOT     ASL-Citizen, the 96-point pose HDF5s, the CiA corpora, third-party code
                        and published checkpoints (default: <repo>/data/external)
    PIB_OUTPUT_ROOT   run records, checkpoints, logits dumps and reader JSONs
                        (default: <repo>/outputs)

A config writes a path as `${PIB_DATA_ROOT}/...`; `expand_path` resolves it.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

ENV_DEFAULTS = {
    "PIB_DATA_ROOT": REPO_ROOT / "data" / "external",
    "PIB_OUTPUT_ROOT": REPO_ROOT / "outputs",
}
_VAR = re.compile(r"\$\{(\w+)\}|\$(\w+)")
_ENV_LOADED = False


def load_env(path: str | Path | None = None) -> None:
    """Load `<repo>/.env` (or `path`) into `os.environ` without overriding what is already set.
    Uses python-dotenv when installed and a minimal KEY=VALUE parser otherwise, so `import playbackward`
    keeps needing numpy and pyyaml only."""
    global _ENV_LOADED
    if path is None and _ENV_LOADED:
        return
    env_file = Path(path) if path is not None else REPO_ROOT / ".env"
    if path is None:
        _ENV_LOADED = True
    if not env_file.is_file():
        return
    try:
        from dotenv import load_dotenv
    except ImportError:
        for line in env_file.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            key = key.removeprefix("export ").strip()
            os.environ.setdefault(key, value.strip().strip("'\""))
    else:
        load_dotenv(env_file, override=False)


def env_root(name: str) -> Path:
    """`PIB_DATA_ROOT` or `PIB_OUTPUT_ROOT`, from the environment / `.env`, else the default."""
    load_env()
    value = os.environ.get(name)
    if value:
        return Path(value).expanduser()
    if name in ENV_DEFAULTS:
        return ENV_DEFAULTS[name]
    raise KeyError(f"environment variable {name} is not set (see .env.example)")


def data_root() -> Path:
    return env_root("PIB_DATA_ROOT")


def output_root() -> Path:
    return env_root("PIB_OUTPUT_ROOT")


def expand_vars(text: str) -> str:
    """Replace `${VAR}` / `$VAR` with its value (the two PIB roots fall back to their defaults).
    An unknown, unset variable is an error rather than an empty string."""
    return _VAR.sub(lambda m: str(env_root(m.group(1) or m.group(2))), text)


def expand_path(value: str | Path) -> Path:
    return Path(expand_vars(str(value))).expanduser()


@dataclass(frozen=True)
class MethodConfig:
    """The hyperparameters of the auxiliary ranking term (docs/paper/protocol.md § Notation)."""

    gamma: float
    tau: float
    lambda_aux: float
    num_frames: int
    seed: int

    def __post_init__(self) -> None:
        if self.tau <= 0:
            raise ValueError(f"tau must be > 0 (it divides the ranking margin); got {self.tau}")
        if self.gamma < 0:
            raise ValueError(f"gamma is a margin and must be >= 0; got {self.gamma}")
        if self.lambda_aux < 0:
            raise ValueError(f"lambda_aux must be >= 0; got {self.lambda_aux}")
        if self.num_frames < 2:
            raise ValueError(f"num_frames must be >= 2 for a delta to exist; got {self.num_frames}")


@dataclass(frozen=True)
class DataConfig:
    """Where a dataset's clips, poses and splits live, and what its `V` axis means."""

    dataset: str
    pose_layout: str
    splits_dir: Path
    video_dir: Path
    metadata_csv: Path
    pose96_split_dir: Path
    cache_dir: Path
    outputs_dir: Path
    split_files: dict[str, str]
    subject_field: str

    def split_path(self, split: str) -> Path:
        if split not in self.split_files:
            raise KeyError(f"{self.dataset} has no split {split!r}; known: {sorted(self.split_files)}")
        return self.splits_dir / self.split_files[split]


def asl_citizen() -> DataConfig:
    """`configs/asl/asl_citizen.yaml`: the one place the ASL-Citizen paths are written, relative to
    `PIB_DATA_ROOT` / `PIB_OUTPUT_ROOT`."""
    return load_config(REPO_ROOT / "configs" / "asl" / "asl_citizen.yaml", DataConfig)


@dataclass(frozen=True)
class VideoDataConfig:
    """Where a CiA dataset's clips and the authors' chiral splits live (`configs/cia/*.yaml`)."""

    dataset: str
    clip_dir: Path
    splits_dir: Path
    num_frames: int
    subject_field: str

    def split_path(self, split: str) -> Path:
        """The authors' CSV for one split. `train` and `validation` are all CiA publishes."""
        if split not in ("train", "validation"):
            raise KeyError(f"CiA publishes train and validation only; got {split!r}")
        return self.splits_dir / f"cia-{self.dataset}-{split}.csv"


def _coerce(value: Any, annotation: Any) -> Any:
    """Convert a YAML scalar to the field's declared type, for the few types configs actually use."""
    if annotation is Path or annotation == "Path":
        return expand_path(value)
    if annotation is float or annotation == "float":
        return float(value)
    if annotation is int or annotation == "int":
        return int(value)
    return value


def load_config[T](path: str | Path, schema: type[T]) -> T:
    """Read `path` and build `schema`. Raises on a missing key, an unknown key, or a bad value."""
    if not is_dataclass(schema):
        raise TypeError(f"{schema!r} is not a dataclass")
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")
    raw = yaml.safe_load(path.read_text())
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected a YAML mapping, got {type(raw).__name__}")

    declared = {f.name: f for f in fields(schema)}
    missing = sorted(set(declared) - set(raw))
    unknown = sorted(set(raw) - set(declared))
    if missing or unknown:
        parts = []
        if missing:
            parts.append(f"missing keys: {', '.join(missing)}")
        if unknown:
            parts.append(f"unknown keys: {', '.join(unknown)}")
        raise ValueError(f"{path} does not match {schema.__name__} — " + "; ".join(parts))

    return schema(**{name: _coerce(raw[name], f.type) for name, f in declared.items()})
