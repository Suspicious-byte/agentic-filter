import pytest

from agentic_filter.config import ROOT
from agentic_filter.graphs.features import FLAG_DIMS, load_vocab, node_features

NODE_LABELS = ROOT / "configs" / "node_labels.yaml"
RISKY = ROOT / "configs" / "risky_tokens.yaml"


@pytest.fixture(scope="module")
def vocab():
    return load_vocab(NODE_LABELS, RISKY)


def node(nid, label, parent, name="", code="", ctype="", arg=-1, line=1):
    return {
        "id": nid,
        "label": label,
        "line": line,
        "name": name,
        "code": code,
        "parent": parent,
        "ctype": ctype,
        "order": 0,
        "argIndex": arg,
    }


def loop_with_index(index_label, arg=2):
    """method -> for-loop -> assignment -> p[i], with the subscript swappable."""
    return [
        node("1", "METHOD", "0", name="f"),
        node("2", "CONTROL_STRUCTURE", "1", ctype="FOR", code="for (...)"),
        node("3", "CALL", "2", name="<operator>.assignment"),
        node("4", "CALL", "3", name="<operator>.indirectIndexAccess", code="p[i]"),
        node("5", "IDENTIFIER", "4", name="p", arg=1),
        node("6", index_label, "4", name="i", arg=arg),
    ]


def test_dim_is_labels_plus_unk_plus_flags(vocab):
    assert vocab.dim == len(vocab.labels) + 1 + FLAG_DIMS
    assert FLAG_DIMS == 7


def test_every_row_has_the_vocab_dim(vocab):
    nodes = loop_with_index("LITERAL")
    rows = node_features(["3", "4"], nodes, vocab)
    assert {len(r) for r in rows} == {vocab.dim}


def test_type_one_hot_is_exactly_one(vocab):
    nodes = loop_with_index("LITERAL")
    rows = node_features([n["id"] for n in nodes], nodes, vocab)
    for row in rows:
        assert sum(row[: len(vocab.labels) + 1]) == 1.0


def test_unknown_label_lands_in_unk(vocab):
    nodes = [node("1", "METHOD", "0"), node("2", "NO_SUCH_LABEL", "1")]
    row = node_features(["2"], nodes, vocab)[0]
    assert row[vocab.unk_index] == 1.0


def test_deref_is_found_in_the_subtree_not_just_on_the_node(vocab):
    nodes = loop_with_index("IDENTIFIER")
    flags = len(vocab.labels) + 1
    # The assignment is a PDG node; the dereference is two levels below it and is
    # not a PDG node at all, which is the whole point of the projection.
    assign = node_features(["3"], nodes, vocab)[0]
    assert assign[flags + 4] == 1.0


def test_constant_index_needs_a_literal_subscript(vocab):
    flags = len(vocab.labels) + 1
    const = node_features(["3"], loop_with_index("LITERAL"), vocab)[0]
    variable = node_features(["3"], loop_with_index("IDENTIFIER"), vocab)[0]
    assert const[flags + 5] == 1.0
    assert variable[flags + 5] == 0.0


def test_constant_index_ignores_a_literal_in_the_base_position(vocab):
    flags = len(vocab.labels) + 1
    # argIndex 1 is the base being indexed, not the subscript.
    row = node_features(["3"], loop_with_index("LITERAL", arg=1), vocab)[0]
    assert row[flags + 5] == 0.0


def test_loop_flag_comes_from_an_ancestor(vocab):
    flags = len(vocab.labels) + 1
    inside = node_features(["3"], loop_with_index("LITERAL"), vocab)[0]
    nodes = loop_with_index("LITERAL")
    nodes[1] = node("2", "CONTROL_STRUCTURE", "1", ctype="IF", code="if (...)")
    outside = node_features(["3"], nodes, vocab)[0]
    assert inside[flags + 3] == 1.0
    assert outside[flags + 3] == 0.0


def test_risky_alloc_and_free_are_separate_dimensions(vocab):
    flags = len(vocab.labels) + 1
    nodes = [
        node("1", "METHOD", "0"),
        node("2", "CALL", "1", name="strcpy"),
        node("3", "CALL", "1", name="malloc"),
        node("4", "CALL", "1", name="free"),
        node("5", "CALL", "1", name="harmless_helper"),
    ]
    risky, alloc, free, plain = node_features(["2", "3", "4", "5"], nodes, vocab)
    assert (risky[flags], risky[flags + 1], risky[flags + 2]) == (1.0, 0.0, 0.0)
    assert (alloc[flags], alloc[flags + 1], alloc[flags + 2]) == (1.0, 1.0, 0.0)
    assert (free[flags], free[flags + 1], free[flags + 2]) == (1.0, 0.0, 1.0)
    assert (plain[flags], plain[flags + 1], plain[flags + 2]) == (0.0, 0.0, 0.0)


def test_cpp_new_and_delete_flag_like_malloc_and_free_but_array_alloc_does_not(vocab):
    # <operator>.alloc also marks C stack arrays, so it is not an allocation.
    flags = len(vocab.labels) + 1
    nodes = [
        node("1", "METHOD", "0"),
        node("2", "CALL", "1", name="<operator>.new", code="new char[10]"),
        node("3", "CALL", "1", name="<operator>.delete", code="delete [] p"),
        node("4", "CALL", "1", name="<operator>.alloc", code="buf[10]"),
    ]
    new, delete, array = node_features(["2", "3", "4"], nodes, vocab)
    assert (new[flags], new[flags + 1], new[flags + 2]) == (1.0, 1.0, 0.0)
    assert (delete[flags], delete[flags + 1], delete[flags + 2]) == (1.0, 0.0, 1.0)
    assert (array[flags], array[flags + 1], array[flags + 2]) == (0.0, 0.0, 0.0)


def test_juliet_macro_spellings_flag_as_the_calls_they_expand_to(vocab):
    flags = len(vocab.labels) + 1
    nodes = [
        node("1", "METHOD", "0"),
        node("2", "CALL", "1", name="ALLOCA"),
        node("3", "CALL", "1", name="SNPRINTF"),
        node("4", "CALL", "1", name="new"),
    ]
    alloca, snprintf, bare = node_features(["2", "3", "4"], nodes, vocab)
    assert (alloca[flags], alloca[flags + 1]) == (1.0, 1.0)
    assert (snprintf[flags], snprintf[flags + 1]) == (1.0, 0.0)
    # Only Joern's operator name stands for the keyword.
    assert bare[flags] == 0.0


def test_depth_is_normalised_into_the_unit_interval(vocab):
    nodes = loop_with_index("LITERAL")
    flags = len(vocab.labels) + 1
    rows = node_features([n["id"] for n in nodes], nodes, vocab)
    depths = [r[flags + 6] for r in rows]
    assert min(depths) == 0.0
    assert max(depths) == 1.0
    assert all(0.0 <= d <= 1.0 for d in depths)


def test_a_pdg_node_missing_from_the_sidecar_is_an_error(vocab):
    nodes = [node("1", "METHOD", "0")]
    with pytest.raises(KeyError, match="absent from the sidecar"):
        node_features(["1", "999"], nodes, vocab)


def test_flags_stop_at_another_pdg_node(vocab):
    """A node's region ends where the next PDG node begins."""
    flags = len(vocab.labels) + 1
    nodes = loop_with_index("LITERAL")
    # "3" (the assignment) is a PDG node sitting between the method and the
    # index expression, so the method must not inherit the dereference.
    method_only = node_features(["1"], nodes, vocab)[0]
    method_bounded = node_features(["1", "3"], nodes, vocab)[0]
    assert method_only[flags + 4] == 1.0
    assert method_bounded[flags + 4] == 0.0
