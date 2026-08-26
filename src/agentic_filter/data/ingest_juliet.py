"""Juliet Test Suite -> canonical records (BUILD_SPEC §5.2).

Juliet is machine-generated: one testcase per file, a `_bad` function and one or
more `good*` counterparts. Only the CWEs named in the config are read.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from agentic_filter.data.cfunc import functions, mask
from agentic_filter.data.records import RAW, Ingest, Record

log = logging.getLogger(__name__)

# Trailing flow variant: _01 .. _22 are self-contained, _51a/_51b and friends
# split source from sink across files.
_VARIANT = re.compile(r"_(\d+)([a-z])?$")
_BARE_CALL = re.compile(r"^[A-Za-z_]\w*\s*\(\s*\)$")


def ingest(cwes: list[str], max_loc: int, root: Path | None = None) -> Ingest:
    root = root or RAW / "juliet"
    if not root.is_dir():
        raise FileNotFoundError(
            f"{root} not found. Download the Juliet C/C++ test suite from "
            f"https://samate.nist.gov/SARD/test-suites and extract it so that "
            f"{root}/**/CWE121_*.c exists."
        )

    # Juliet CWE ids are 2-4 digits, so the filename prefix is matched rather
    # than sliced, and the config value is carried through verbatim.
    by_prefix = {c.replace("-", "") + "_": c for c in cwes}
    out = Ingest()
    files = 0
    for path in sorted(root.rglob("*")):
        if path.suffix not in {".c", ".cpp"}:
            continue
        cwe = next((v for p, v in by_prefix.items() if path.name.startswith(p)), None)
        if cwe is None:
            continue
        files += 1
        _ingest_file(path, cwe, max_loc, out)

    log.info("juliet: %d files, %d functions kept", files, len(out.records))
    return out


def _ingest_file(path: Path, cwe: str, max_loc: int, out: Ingest) -> None:
    try:
        src = path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        # A few testcases carry latin-1 bytes in comments. Recoverable, and not an
        # exclusion, so it stays out of the counter the paper reports.
        src = path.read_text(encoding="latin-1")
        log.warning("juliet: %s decoded as latin-1", path.name)

    variant = _VARIANT.search(path.stem)
    multifile = bool(variant and variant.group(2))
    family = path.stem[: variant.start()] if variant else path.stem

    found = functions(src)
    if not found:
        out.excluded["no_function_extracted"] += 1
        return

    for fn in found:
        label = _label(fn.name)
        if label is None:
            out.excluded["juliet_unlabelled"] += 1
        elif multifile:
            # The sink lives in a sibling file, so a function labelled vulnerable
            # has no visible defect in its own body. That poisons both the gate
            # and the auditor.
            out.excluded["juliet_multifile_variant"] += 1
        elif _is_dispatcher(fn.text):
            out.excluded["juliet_dispatcher"] += 1
        elif fn.text.count("\n") + 1 > max_loc:
            out.excluded["over_max_loc"] += 1
        else:
            out.records.append(
                Record(
                    source=fn.text,
                    label=label,
                    dataset="juliet",
                    cwe=cwe,
                    func_name=fn.name,
                    group=family,
                )
            )


def _label(name: str) -> int | None:
    if name == "bad" or name.endswith("_bad"):
        return 1
    if name.startswith("good") or name.endswith("_good"):
        return 0
    return None


def _is_dispatcher(text: str) -> bool:
    """True for a `_good()` that only calls its siblings.

    Those carry no vulnerability logic of their own; keeping them would pad the
    safe class with trivially-safe functions and flatter every gate equally.
    """
    body = mask(text)
    stmts = [s.strip() for s in body[body.find("{") + 1 : body.rfind("}")].split(";")]
    stmts = [s for s in stmts if s]
    return bool(stmts) and all(_BARE_CALL.match(s) for s in stmts)
