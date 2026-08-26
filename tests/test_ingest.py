import json
from pathlib import Path

import pytest

from agentic_filter.data import ingest_juliet, ingest_primevul

FIXTURES = Path(__file__).parent / "fixtures"
CWES = ["CWE-121", "CWE-122"]


@pytest.fixture(scope="module")
def juliet():
    return ingest_juliet.ingest(CWES, max_loc=500, root=FIXTURES / "juliet")


def test_juliet_labels_bad_and_good(juliet):
    by_name = {r.func_name: r for r in juliet.records}
    assert by_name["CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket_01_bad"].label == 1
    assert by_name["goodG2B"].label == 0
    assert by_name["goodB2G"].label == 0


def test_juliet_excludes_dispatchers(juliet):
    assert not any(r.func_name.endswith("_good") for r in juliet.records)
    assert juliet.excluded["juliet_dispatcher"] == 2


def test_juliet_excludes_multifile_variants(juliet):
    assert juliet.excluded["juliet_multifile_variant"] == 1
    assert not any("_51_bad" in r.func_name for r in juliet.records)


def test_juliet_filters_on_configured_cwes(juliet):
    assert {r.cwe for r in juliet.records} == {"CWE-121", "CWE-122"}


def test_juliet_groups_by_testcase_family(juliet):
    groups = {r.func_name: r.group for r in juliet.records}
    assert groups["goodB2G"] == "CWE121_Stack_Based_Buffer_Overflow__CWE129_connect_socket"
    assert len({r.group for r in juliet.records}) == 2


def test_juliet_max_loc_excludes(juliet):
    small = ingest_juliet.ingest(CWES, max_loc=10, root=FIXTURES / "juliet")
    assert small.excluded["over_max_loc"] > 0
    assert all(r.loc <= 10 for r in small.records)


def test_juliet_missing_archive_names_the_path(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"samate\.nist\.gov"):
        ingest_juliet.ingest(CWES, max_loc=500, root=tmp_path / "absent")


@pytest.fixture(scope="module")
def primevul():
    return ingest_primevul.ingest(max_loc=500, root=FIXTURES / "primevul")


def test_primevul_maps_fields(primevul):
    r = next(r for r in primevul.records if r.commit == "a1b2c3d")
    assert (r.label, r.project, r.cwe, r.dataset) == (1, "nginx", "CWE-119", "primevul")
    assert r.func_name == "handle"
    assert r.group == "nginx"


def test_primevul_accepts_cwe_as_string_or_list(primevul):
    assert next(r for r in primevul.records if r.commit == "d1b2c3d").cwe == "CWE-120"
    assert next(r for r in primevul.records if r.commit == "a2b2c3d").cwe is None


def test_primevul_max_loc_excludes():
    got = ingest_primevul.ingest(max_loc=20, root=FIXTURES / "primevul")
    assert got.excluded["over_max_loc"] == 1
    assert all(r.loc <= 20 for r in got.records)


def test_primevul_missing_field_lists_the_keys(tmp_path):
    (tmp_path / "primevul_train.jsonl").write_text(
        json.dumps({"func": "int f(void){}", "target": 1, "project": "x"}) + "\n"
    )
    with pytest.raises(KeyError, match="commit_id"):
        ingest_primevul.ingest(max_loc=500, root=tmp_path)


def test_primevul_ignores_paired_files(tmp_path):
    payload = json.dumps({"func": "int f(void){}", "target": 1, "project": "x", "commit_id": "c"})
    (tmp_path / "primevul_train.jsonl").write_text(payload + "\n")
    (tmp_path / "primevul_train_paired.jsonl").write_text(payload + "\n")
    assert len(ingest_primevul.ingest(max_loc=500, root=tmp_path).records) == 1
