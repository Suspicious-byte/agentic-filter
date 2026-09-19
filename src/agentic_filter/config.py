"""Config schema and loader. Every knob in the experiment lives in configs/*.yaml."""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

ROOT = Path(__file__).resolve().parents[2]


class Base(BaseModel):
    # Unknown keys are a typo in a yaml file, not an extension point.
    model_config = ConfigDict(extra="forbid")


class SplitConfig(Base):
    train: float = Field(gt=0, lt=1)
    val: float = Field(gt=0, lt=1)
    test: float = Field(gt=0, lt=1)
    group_by: Literal["project", "none"]

    @model_validator(mode="after")
    def _fractions_sum_to_one(self) -> SplitConfig:
        total = self.train + self.val + self.test
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions sum to {total}, expected 1.0")
        return self


Source = Literal["juliet", "primevul", "diversevul"]


class DataConfig(Base):
    sources: list[Source]
    juliet_cwes: list[str]
    split: SplitConfig
    max_loc: int = Field(gt=0)
    # Applied after dedup, stratified on label. The corpus is bounded by Joern
    # wall-clock and by auditor.max_calls, not by how much data exists.
    source_caps: dict[Source, int | None] = Field(default_factory=dict)
    limit: int | None = Field(default=None, gt=0)


class GraphsConfig(Base):
    feature_version: str
    joern_shard_size: int = Field(gt=0)
    joern_timeout_s: int = Field(gt=0)
    # §3 assumes joern on PATH. It is not reachable there under every launcher
    # (a desktop-app session inherits no login shell), and a reviewer's install
    # may sit anywhere, so an explicit path overrides the PATH lookup.
    joern_bin: Path | None = None


class G1Config(Base):
    vocab: Path
    length_normalised: bool


class GnnConfig(Base):
    hidden: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    layers: int = Field(gt=0)


class G3Config(Base):
    lr: float = Field(gt=0)
    epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    seeds: list[int] = Field(min_length=1)


class GatesConfig(Base):
    g1: G1Config
    gnn: GnnConfig
    g3: G3Config


class PriceConfig(Base):
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class AuditorConfig(Base):
    provider: Literal["mock", "openai_compatible"]
    base_url: str | None
    model: str
    temperature: float = Field(ge=0)
    prompt_version: str
    concurrency: int = Field(gt=0)
    audit_splits: list[Literal["train", "val", "test"]] = Field(min_length=1)
    max_calls: int = Field(gt=0)
    max_cost_usd: float = Field(ge=0)
    price_per_1m: PriceConfig

    @model_validator(mode="after")
    def _real_provider_needs_base_url(self) -> AuditorConfig:
        if self.provider == "openai_compatible" and not self.base_url:
            raise ValueError("provider openai_compatible requires auditor.base_url")
        if "train" in self.audit_splits:
            raise ValueError("auditing the train split would leak audited labels into fitting")
        return self


class EvalConfig(Base):
    bootstrap_n: int = Field(gt=0)
    recall_retained_targets: list[float] = Field(min_length=1)

    @model_validator(mode="after")
    def _targets_are_fractions(self) -> EvalConfig:
        bad = [t for t in self.recall_retained_targets if not 0 < t <= 1]
        if bad:
            raise ValueError(f"recall_retained_targets must be in (0, 1], got {bad}")
        return self


class Config(Base):
    run_id: str
    seed: int
    data: DataConfig
    graphs: GraphsConfig
    gates: GatesConfig
    auditor: AuditorConfig
    eval: EvalConfig

    @property
    def run_dir(self) -> Path:
        return ROOT / "results" / "runs" / self.run_id


def git_sha() -> str:
    """Short HEAD sha, or "nogit" before the first commit / outside a checkout."""
    r = subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
        capture_output=True,
        text=True,
    )
    return r.stdout.strip() if r.returncode == 0 else "nogit"


def _merge(base: dict[str, Any], overlay: dict[str, Any]) -> dict[str, Any]:
    out = dict(base)
    for k, v in overlay.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def _read(path: Path, seen: set[Path]) -> dict[str, Any]:
    path = path.resolve()
    if path in seen:
        raise ValueError(f"config extends cycle at {path}")
    seen.add(path)
    raw = yaml.safe_load(path.read_text()) or {}
    parent = raw.pop("extends", None)
    if parent is None:
        return raw
    return _merge(_read(path.parent / parent, seen), raw)


def load_config(path: Path | str) -> Config:
    """Load a config, resolving `extends` overlays and `run_id: auto`."""
    raw = _read(Path(path), set())
    if raw.get("run_id") == "auto":
        raw["run_id"] = f"{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{git_sha()}"
    return Config.model_validate(raw)
