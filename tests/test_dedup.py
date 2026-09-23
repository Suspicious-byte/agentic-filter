import pytest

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


def test_literal_contents_survive_normalisation():
    """A fix that shortens a copied string must not look like a duplicate."""
    vulnerable = 'void f(char *d){ char b[8]; strcpy(b, "AAAAAAAAAAAAAAAA"); }'
    fixed = 'void f(char *d){ char b[8]; strcpy(b, "AAA"); }'
    assert normalise(vulnerable) != normalise(fixed)
    assert "AAAAAAAAAAAAAAAA" in normalise(vulnerable)


def test_words_inside_a_literal_are_not_renamed():
    kept = normalise('void f(void){ log("buffer overflow in parser"); }')
    assert "buffer overflow in parser" in kept


def test_the_defined_name_is_renamed_so_renamed_copies_collide():
    """Two bodies differing only in identifiers are one duplicate, not two records."""
    a = 'void bad_one(void){ char buf[10]; char *p = buf; strcpy(p, "x"); }'
    b = 'void bad_two(void){ char dst[10]; char *q = dst; strcpy(q, "x"); }'
    assert normalise(a) == normalise(b)


def test_call_targets_still_keep_their_names():
    """Renaming these would collapse two different defects into one duplicate."""
    assert normalise("void f(void){ strcpy(a, b); }") != normalise("void f(void){ strcat(a, b); }")
    assert "strcpy" in normalise("void f(void){ strcpy(a, b); }")


def test_a_recursive_call_is_renamed_with_its_definition():
    kept = normalise("int fact(int n){ return n * fact(n - 1); }")
    assert "fact" not in kept


def test_a_call_after_a_literal_keeps_its_name():
    """Renaming ran over slices, so the lookahead read the wrong character."""
    with_lit = 'void f(void) { log("hi"); strcpy(a, b); }'
    assert "strcpy" in normalise(with_lit)
    other = 'void f(void) { log("hi"); strcat(a, b); }'
    assert normalise(with_lit) != normalise(other)


def test_whitespace_inside_a_literal_is_significant():
    """ "a b" fits a 4-byte buffer where "a     b" overflows it."""
    fits = 'void f(void) { char b[4]; strcpy(b, "a b"); }'
    overflows = 'void f(void) { char b[4]; strcpy(b, "a     b"); }'
    assert normalise(fits) != normalise(overflows)
    assert '"a     b"' in normalise(overflows)


def test_whitespace_outside_literals_is_still_collapsed():
    assert normalise("void  f(void)\n{\n  return;\n}") == normalise("void f(void) { return; }")


def test_numeric_literals_are_kept_whole():
    """0x10 and 0x40 are a 16- and a 64-byte buffer; renaming x10 merged them."""
    small = "void f(char *s){ char b[0x10]; memcpy(b, s, 0x10); }"
    large = "void f(char *s){ char b[0x40]; memcpy(b, s, 0x40); }"
    assert normalise(small) != normalise(large)
    assert "0x10" in normalise(small)


@pytest.mark.parametrize(
    ("a", "b"),
    [
        ("double d = 1e5;", "double d = 1e9;"),
        ("float x = 1.5f;", "float x = 1.5L;"),
        ("g(10UL);", "g(99UL);"),
        ("double d = .5;", "double d = .25;"),
    ],
)
def test_numeric_forms_survive_normalisation(a, b):
    assert normalise(f"void f(void){{ {a} }}") != normalise(f"void f(void){{ {b} }}")


def test_a_numeric_suffix_does_not_take_an_identifier_slot():
    """The f of 1.5f was renamed v1, the same name as the function itself."""
    assert normalise("void f(void){ float x = 1.5f; }") == "void v1(void){ float v2 = 1.5f; }"


def test_an_encoding_prefix_stays_with_its_literal():
    assert normalise('void f(void){ g(L"x"); }') != normalise('void f(void){ g(u"x"); }')


def test_a_directive_line_break_survives_normalisation():
    guarded = "void f(void) {\n#ifdef X\n  g();\n#endif\n}"
    swallowed = "void f(void) {\n#ifdef X g();\n#endif\n}"
    assert normalise(guarded) != normalise(swallowed)


def test_near_dedup_still_ignores_comments():
    with_comment = "void f(void) {\n  x = 1; // note\n  y = 2;\n}"
    without = "void f(void) {\n  x = 1;\n  y = 2;\n}"
    assert normalise(with_comment) == normalise(without)


def test_exact_dedup_keeps_a_line_moved_into_a_comment():
    """Two different functions shared a fid, so one was dropped as an exact copy."""
    code = Record(source="int f(void) {\n  int n = 10; // limit\n  n = 100;\n  return n;\n}")
    commented = Record(source="int f(void) {\n  int n = 10; // limit n = 100;\n  return n;\n}")
    assert code.fid != commented.fid
    kept, counts = dedup([code, commented])
    assert counts["exact_duplicate"] == 0
    assert len(kept) == 2
