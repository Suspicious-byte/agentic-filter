from agentic_filter.data.dedup import dedup, normalise
from agentic_filter.data.records import Record

STRCPY = "int f(char *in)\n{\n    char buf[64];\n    strcpy(buf, in);\n}"
STRCAT = "int f(char *in)\n{\n    char buf[64];\n    strcat(buf, in);\n}"
RENAMED = "int f(char *src)\n{\n    char dest[64];\n    strcpy(dest, src);\n}"


def rec(source, label=0, dataset="primevul", project="p"):
    return Record(source=source, label=label, dataset=dataset, project=project, group=project)


def test_normalise_renames_locals():
    assert normalise(STRCPY) == normalise(RENAMED)


def test_normalise_keeps_call_targets():
    # strcpy and strcat are the signal G1 scores on; collapsing them would make
    # two different defects look like one duplicate.
    assert normalise(STRCPY) != normalise(STRCAT)
    assert "strcpy" in normalise(STRCPY)


def test_normalise_drops_comments():
    assert normalise("int f(void)\n{\n    /* note */ return 0;\n}") == normalise(
        "int f(void)\n{\n    return 0;\n}"
    )


def test_exact_duplicates_dropped():
    kept, counts = dedup([rec(STRCPY), rec(STRCPY + "\n"), rec(STRCAT)])
    assert len(kept) == 2
    assert counts["exact_duplicate"] == 1


def test_near_duplicates_dropped():
    kept, counts = dedup([rec(STRCPY), rec(RENAMED)])
    assert len(kept) == 1
    assert counts["near_duplicate"] == 1


def test_conflicting_labels_are_counted_not_hidden():
    _, counts = dedup([rec(STRCPY, label=1), rec(RENAMED, label=0)])
    assert counts["near_duplicate_label_conflict"] == 1


def test_dedup_is_order_independent():
    a = dedup([rec(STRCPY), rec(STRCAT), rec(RENAMED)])[0]
    b = dedup([rec(RENAMED), rec(STRCAT), rec(STRCPY)])[0]
    assert [r.fid for r in a] == [r.fid for r in b]
