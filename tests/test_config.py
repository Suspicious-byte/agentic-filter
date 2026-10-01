import pytest
import yaml
from pydantic import ValidationError

from agentic_filter.config import ROOT, load_config

DEFAULT = ROOT / "configs" / "default.yaml"
SMOKE = ROOT / "configs" / "smoke.yaml"


def test_default_loads():
    cfg = load_config(DEFAULT)
    assert cfg.run_id != "auto"
    assert cfg.auditor.provider == "mock"
    assert cfg.gates.gnn.hidden == 128


def test_smoke_overlays_default():
    smoke = load_config(SMOKE)
    default = load_config(DEFAULT)
    assert smoke.data.limit == 200
    assert smoke.gates.g3.seeds == [0]
    assert smoke.gates.g3.lr == default.gates.g3.lr
    assert smoke.data.juliet_cwes == default.data.juliet_cwes


def test_unknown_key_rejected(tmp_path):
    path = tmp_path / "c.yaml"
    path.write_text(f"extends: {DEFAULT}\nseeed: 1\n")
    with pytest.raises(ValidationError):
        load_config(path)


def test_split_fractions_must_sum_to_one(tmp_path):
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["data"]["split"] = {"train": 0.7, "val": 0.2, "test": 0.2, "group_by": "project"}
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="sum to"):
        load_config(path)


def test_train_split_may_not_be_audited(tmp_path):
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["auditor"]["audit_splits"] = ["train", "test"]
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="leak"):
        load_config(path)


def test_real_provider_requires_base_url(tmp_path):
    raw = yaml.safe_load(DEFAULT.read_text())
    raw["auditor"]["provider"] = "openai_compatible"
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValidationError, match="base_url"):
        load_config(path)


def test_the_run_configs_load_and_pin_their_auditor():
    prod = load_config(ROOT / "configs" / "production.yaml").auditor
    assert prod.provider == "openai_compatible"
    # One fixed auditor: pinned to one provider, on the prompt chosen on train.
    assert (prod.model, prod.provider_route) == ("openai/gpt-4.1-mini", ["openai"])
    assert (prod.prompt_version, prod.max_output_tokens) == ("v3", 2048)
    first = load_config(ROOT / "configs" / "candidates" / "gpt-4o-mini.yaml").auditor
    # A dated snapshot, never a moving alias.
    assert first.model == "openai/gpt-4o-mini-2024-07-18"
    assert prod.max_calls >= 2 * 16116
    mock = load_config(ROOT / "configs" / "mock.yaml").auditor
    assert mock.provider == "mock" and mock.max_calls >= 2 * 16116
