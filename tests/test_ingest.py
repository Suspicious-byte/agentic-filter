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


def test_split_flow_within_one_file_is_excluded(tmp_path):
    """The defect lives in badSink, so the wrapper body shows nothing to judge."""
    src = tmp_path / "CWE121_Stack_Based_Buffer_Overflow__demo_21.c"
    src.write_text(
        "static void badSink(int data) { char buf[10]; buf[data] = 'x'; }\n"
        "void CWE121_Stack_Based_Buffer_Overflow__demo_21_bad(void)\n"
        "{ int data = 10; badSink(data); }\n"
    )
    got = ingest_juliet.ingest(["CWE-121"], 500, root=tmp_path)
    assert got.records == []
    assert got.excluded["juliet_split_flow"] == 1


def test_split_flow_through_a_function_pointer_is_excluded(tmp_path):
    """The _44 variants never call the sink, they assign it."""
    src = tmp_path / "CWE121_Stack_Based_Buffer_Overflow__demo_44.c"
    src.write_text(
        "static void badSink(char *d) { char b[8]; strcpy(b, d); }\n"
        "void CWE121_Stack_Based_Buffer_Overflow__demo_44_bad(void)\n"
        '{ void (*fp)(char *) = badSink; fp("xxxx"); }\n'
    )
    got = ingest_juliet.ingest(["CWE-121"], 500, root=tmp_path)
    assert got.excluded["juliet_split_flow"] == 1


def test_a_self_contained_testcase_is_still_kept(tmp_path):
    """A same-file guard helper is not a split flow and must not be excluded."""
    src = tmp_path / "CWE121_Stack_Based_Buffer_Overflow__demo_08.c"
    src.write_text(
        "static int staticReturnsTrue(void) { return 1; }\n"
        "void CWE121_Stack_Based_Buffer_Overflow__demo_08_bad(void)\n"
        '{ char b[8]; if (staticReturnsTrue()) { strcpy(b, "AAAAAAAAAAAA"); } }\n'
    )
    got = ingest_juliet.ingest(["CWE-121"], 500, root=tmp_path)
    assert [r.func_name for r in got.records] == ["CWE121_Stack_Based_Buffer_Overflow__demo_08_bad"]
    assert got.excluded["juliet_split_flow"] == 0


def test_the_partner_itself_is_excluded_too(tmp_path):
    """goodG2BSink is labelled safe, but only its dropped caller makes it so."""
    src = tmp_path / "CWE121_Stack_Based_Buffer_Overflow__demo_45.c"
    src.write_text(
        "static void goodG2BSink(char *data)\n"
        '{ char dest[50] = ""; SNPRINTF(dest, strlen(data), "%s", data); }\n'
        "static void goodG2BSource(char *data) { data = badBuf; goodG2BSink(data); }\n"
    )
    got = ingest_juliet.ingest(["CWE-121"], 500, root=tmp_path)
    assert got.records == []
    assert got.excluded["juliet_split_flow"] == 2


def test_a_class_based_variant_is_a_multifile_variant(tmp_path):
    """The 83/84 destructor is the sink for data a driver in _83a.cpp allocated."""
    src = tmp_path / "CWE122_Heap_Based_Buffer_Overflow__cpp_demo_83_bad.cpp"
    src.write_text(
        "namespace CWE122_Heap_Based_Buffer_Overflow__cpp_demo_83\n{\n"
        "CWE122_Heap_Based_Buffer_Overflow__cpp_demo_83_bad::"
        "~CWE122_Heap_Based_Buffer_Overflow__cpp_demo_83_bad()\n"
        "{\n    memcpy(data, source, 100);\n}\n}\n"
    )
    got = ingest_juliet.ingest(["CWE-122"], 500, root=tmp_path)
    assert got.records == []
    assert got.excluded["juliet_multifile_variant"] == 1


def test_a_self_contained_numbered_testcase_is_not_a_class_variant(tmp_path):
    src = tmp_path / "CWE121_Stack_Based_Buffer_Overflow__demo_01.c"
    src.write_text(
        "void CWE121_Stack_Based_Buffer_Overflow__demo_01_bad(void)\n"
        '{ char b[8]; strcpy(b, "AAAAAAAAAAAA"); }\n'
    )
    got = ingest_juliet.ingest(["CWE-121"], 500, root=tmp_path)
    assert len(got.records) == 1


def test_a_primevul_record_with_an_unterminated_comment_is_excluded(tmp_path):
    """A diff splice left the closing brace inside a comment: not a function."""
    (tmp_path / "primevul_train.jsonl").write_text(
        json.dumps(
            {
                "func": "int f(int a)\n{\n  /* dropped here\n  return a;\n}\n",
                "target": 1,
                "project": "p",
                "commit_id": "c",
            }
        )
        + "\n"
    )
    got = ingest_primevul.ingest(500, root=tmp_path)
    assert got.records == []
    assert got.excluded["unterminated_comment"] == 1
