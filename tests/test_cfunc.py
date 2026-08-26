from agentic_filter.data.cfunc import functions, mask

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
