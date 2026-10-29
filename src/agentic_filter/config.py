"""Config schema and loader. Every knob in the experiment lives in configs/*.yaml."""

from __future__ import annotations

import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, PositiveFloat, model_validator

ROOT = Path(__file__).resolve().parents[2]
# Where data/, cache/ and results/ live. The repo itself by default; `af smoke`
# points it at a workspace of its own so nothing it writes reaches the real ones.
# Configs and the raw datasets are always read from ROOT.
WORKDIR = Path(os.environ.get("AF_WORKDIR") or ROOT).resolve()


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


class MacroDefine(Base):
    name: str = Field(pattern=r"^[A-Za-z_]\w*$")
    # None expands to nothing. An empty string is refused rather than read the
    # same way: c2cpg crashes on `--define NAME=`.
    value: str | None = Field(default=None, min_length=1)
    source: str = Field(min_length=1)

    @property
    def flag(self) -> str:
        return self.name if self.value is None else f"{self.name}={self.value}"


class MacroProfile(Base):
    projects: list[str] = Field(min_length=1)
    defines: list[MacroDefine] = Field(min_length=1)


class ParserMacros(Base):
    profiles: dict[str, MacroProfile]

    @model_validator(mode="after")
    def _one_profile_per_project(self) -> ParserMacros:
        seen: dict[str, str] = {}
        for name, profile in self.profiles.items():
            for project in profile.projects:
                if project.lower() in seen:
                    raise ValueError(
                        f"project {project!r} is in profiles {seen[project.lower()]!r} and {name!r}"
                    )
                seen[project.lower()] = name
        return self


def load_parser_macros(path: Path) -> ParserMacros:
    return ParserMacros.model_validate(yaml.safe_load(path.read_text()))


class GraphsConfig(Base):
    feature_version: str
    joern_shard_size: int = Field(gt=0)
    joern_timeout_s: int = Field(gt=0)
    # Re-runs of a shard whose JVM exits abnormally, before a canary run decides
    # whether Joern or the input is at fault.
    joern_retries: int = Field(ge=0)
    # How long a killed shard's process group gets to exit on SIGTERM before
    # SIGKILL, and again after it before the export gives up.
    joern_kill_grace_s: float = Field(gt=0)
    # §3 assumes joern on PATH. It is not reachable there under every launcher
    # (a desktop-app session inherits no login shell), and a reviewer's install
    # may sit anywhere, so an explicit path overrides the PATH lookup.
    joern_bin: Path | None = None
    # Macro profiles for c2cpg, per project; see configs/parser_macros.yaml.
    parser_macros: Path


class G1Config(Base):
    vocab: Path
    length_normalised: bool


class GnnConfig(Base):
    hidden: int = Field(gt=0)
    dropout: float = Field(ge=0, lt=1)
    layers: int = Field(gt=0)


class G2Config(Base):
    # feat_v1 flag -> weight it enters the propagated risk channel with.
    channels: dict[str, PositiveFloat] = Field(min_length=1)


class G3Config(Base):
    lr: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    epochs: int = Field(gt=0)
    patience: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    seeds: list[int] = Field(min_length=1)
    # CPU training is bit-reproducible for a seed; CUDA's scatter is not.
    device: Literal["cpu", "cuda"]
    threads: int = Field(gt=0)


class GatesConfig(Base):
    g1: G1Config
    gnn: GnnConfig
    g2: G2Config
    g3: G3Config


class PriceConfig(Base):
    input: float = Field(ge=0)
    output: float = Field(ge=0)


class EstimateConfig(Base):
    sample_n: int = Field(gt=0)
    # Assumptions of the pre-spend estimate only; the ceilings never rely on
    # them (they reserve against the prompt's byte count and max_output_tokens).
    chars_per_token: float = Field(gt=0)
    completion_tokens: int = Field(gt=0)


class MockConfig(Base):
    p_vulnerable: float = Field(ge=0, le=1)
    # Answers without a verdict line, on the first attempt and on both.
    p_malformed: float = Field(ge=0, le=1)
    p_unparseable: float = Field(ge=0, le=1)


class DevConfig(Base):
    # Prompt development: this many train functions from every (dataset, label)
    # cell, so recall and false positives are both measured; never val or test.
    per_cell: int = Field(gt=0)
    max_cost_usd: float = Field(ge=0)
    max_calls: int = Field(gt=0)


class AuditorConfig(Base):
    provider: Literal["mock", "openai_compatible"]
    base_url: str | None
    model: str
    # OpenRouter providers to serve every request, in order, with no fallback,
    # for a model more than one provider serves: one fixed auditor. None lets
    # the router choose, which is fine only when one provider serves it.
    provider_route: list[str] | None = Field(default=None, min_length=1)
    # Name of the environment variable holding the key; the key is never logged.
    api_key_env: str
    # None sends no temperature, for a model that takes none.
    temperature: float | None = Field(ge=0)
    # OpenRouter's reasoning effort, for a model that reasons unless told
    # otherwise. Left out of the dump when unset, so configs and runs from
    # before it keep their recorded identity.
    reasoning_effort: Literal["none", "low", "medium", "high"] | None = Field(
        default=None, exclude_if=lambda v: v is None
    )
    max_output_tokens: int = Field(gt=0)
    prompt_version: str
    concurrency: int = Field(gt=0)
    timeout_s: float = Field(gt=0)
    transport_retries: int = Field(ge=0)
    # First wait before a re-send; it doubles with each one.
    backoff_s: float = Field(ge=0)
    # Requests failing in a row, none answered in between, that halt a pass.
    stop_after_failures: int = Field(gt=0)
    # The longest wait before the next request that a provider's reply may
    # ask for and get.
    max_wait_s: float = Field(gt=0)
    audit_splits: list[Literal["train", "val", "test"]] = Field(min_length=1)
    max_calls: int = Field(gt=0)
    max_cost_usd: float = Field(ge=0)
    price_per_1m: PriceConfig
    estimate: EstimateConfig
    mock: MockConfig
    dev: DevConfig

    @model_validator(mode="after")
    def _real_provider_needs_base_url(self) -> AuditorConfig:
        if self.provider == "openai_compatible" and not self.base_url:
            raise ValueError("provider openai_compatible requires auditor.base_url")
        if "train" in self.audit_splits:
            raise ValueError("auditing the train split would leak audited labels into fitting")
        return self


class EvalConfig(Base):
    bootstrap_n: int = Field(gt=0)
    # A CWE gets its own row in the breakdown with at least this many
    # vulnerable test functions; the rest are pooled as "other".
    cwe_min_positives: int = Field(gt=0)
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
        return WORKDIR / "results" / "runs" / self.run_id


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
