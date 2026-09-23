from agentic_filter.data.cfunc import directive_ends, functions, literal_spans, mask, squeeze

BRACE_TRAPS = """
/* a comment with a } in it */
static const char *msg = "close } brace";

typedef struct { int a; int b; } pair;

enum colour { RED, GREEN };

int add(int a, int b)
{
    return a + b;   // trailing } comment
}

void noop(void) { }
"""


def test_mask_preserves_offsets_and_newlines():
    m = mask(BRACE_TRAPS)
    assert len(m) == len(BRACE_TRAPS)
    assert m.count("\n") == BRACE_TRAPS.count("\n")


def test_mask_blanks_braces_inside_comments_and_strings():
    m = mask(BRACE_TRAPS)
    assert "a comment" not in m
    assert "close } brace" not in m
    assert m.count("}") == BRACE_TRAPS.count("}") - 3


def test_functions_skips_type_definitions():
    assert [f.name for f in functions(BRACE_TRAPS)] == ["add", "noop"]


def test_function_text_is_the_whole_definition():
    add = functions(BRACE_TRAPS)[0]
    assert add.text.startswith("int add(int a, int b)")
    assert add.text.endswith("}")
    assert "return a + b;" in add.text


def test_string_brace_does_not_truncate_the_body():
    src = 'void f(void)\n{\n    puts("}");\n    puts("end");\n}\n'
    (fn,) = functions(src)
    assert 'puts("end");' in fn.text


def test_multi_line_signature():
    src = "static void\nlong_name(int a,\n          int b)\n{\n    return;\n}\n"
    (fn,) = functions(src)
    assert fn.name == "long_name"
    assert fn.text.startswith("static void")


def test_unbalanced_braces_stop_extraction():
    src = "void ok(void) { }\nvoid broken(void) {\n    if (1) {\n"
    assert [f.name for f in functions(src)] == ["ok"]


def test_start_line_is_one_based():
    assert functions("\n\nvoid f(void) { }\n")[0].start_line == 3


def test_functions_are_found_inside_a_namespace():
    """Juliet's C++ testcases wrap every function in a namespace block."""
    src = (
        '#include "std_testcase.h"\n'
        "namespace CWE121_Something_62\n"
        "{\n"
        "void badSource(void *&data) { data = 0; }\n"
        "void goodG2BSource(void *&data) { data = 1; }\n"
        "}\n"
    )
    assert [f.name for f in functions(src)] == ["badSource", "goodG2BSource"]


def test_functions_are_found_inside_extern_c():
    src = 'extern "C"\n{\nint f(void) { return 1; }\n}\n'
    assert [f.name for f in functions(src)] == ["f"]


def test_a_struct_body_is_still_not_descended_into():
    """Only namespace and extern "C" are transparent; a struct is not."""
    src = "struct S {\n  int a;\n  int b;\n};\nint f(void) { return 1; }\n"
    assert [f.name for f in functions(src)] == ["f"]


def test_literal_spans_report_contents_not_quotes():
    src = 'void f(void){ p("ab"); }'
    assert [src[a:b] for a, b in literal_spans(src)] == ["ab"]


def test_squeeze_keeps_the_line_break_that_ends_a_line_comment():
    """Collapsed, the next line moved inside the comment and two functions merged."""
    code = "int f(void) {\n  int n = 10; // limit\n  n = 100;\n  return n;\n}"
    commented = "int f(void) {\n  int n = 10; // limit n = 100;\n  return n;\n}"
    assert squeeze(code) != squeeze(commented)


def test_squeeze_keeps_the_line_break_that_ends_a_directive():
    guarded = "void f(void) {\n#ifdef X\n  g();\n#endif\n}"
    swallowed = "void f(void) {\n#ifdef X g();\n#endif\n}"
    assert squeeze(guarded) != squeeze(swallowed)


def test_squeeze_is_still_insensitive_to_layout():
    a = "int f(void) {\n  int n = 10; // limit\n  n = 100;\n}"
    b = "int f(void)\n{\n        int n = 10;   // limit\n     n = 100;\n}"
    assert squeeze(a) == squeeze(b)


def test_a_directive_continues_across_a_trailing_backslash():
    masked = mask("#define M(a) \\\n  a + 1\nint x;\n")
    ends = directive_ends(masked)
    # Only the newline after "a + 1" ends the directive, not the one after "\".
    assert ends == {masked.index("a + 1") + len("a + 1")}


def test_a_hash_inside_a_literal_is_not_a_directive():
    assert directive_ends(mask('void f(void) {\n  p("#no");\n}\n')) == set()
