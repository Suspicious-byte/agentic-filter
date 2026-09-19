"""Grouped, stratified train/val/test assignment (BUILD_SPEC §5.3)."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict

from agentic_filter.data.records import SPLITS_JSON, Record


def subsample(records: list[Record], n: int, rng: random.Random) -> list[Record]:
    """Cut to n records, stratified on label so the corpus prevalence is unchanged.

    Prevalence is not a nuisance parameter here: calls-saved depends directly on
    how rare vulnerable functions are, so a subsample that shifts it would change
    the headline number.
    """
    if len(records) <= n:
        return records
    by_label: dict[int, list[Record]] = {0: [], 1: []}
    for r in sorted(records, key=lambda r: r.fid):
        by_label[r.label].append(r)
    n_pos = min(round(n * len(by_label[1]) / len(records)), len(by_label[1]))
    n_neg = min(n - n_pos, len(by_label[0]))
    return rng.sample(by_label[1], n_pos) + rng.sample(by_label[0], n_neg)


def apply_caps(
    records: list[Record], caps: dict[str, int | None], rng: random.Random
) -> tuple[list[Record], Counter[str]]:
    """Per-source size caps, applied after dedup so they count unique functions."""
    dropped: Counter[str] = Counter()
    by_source: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        by_source[r.dataset].append(r)

    kept: list[Record] = []
    for source in sorted(by_source):
        rs = by_source[source]
        cap = caps.get(source)
        if cap is None or len(rs) <= cap:
            kept.extend(rs)
            continue
        taken = subsample(rs, cap, rng)
        dropped[f"{source}_over_cap"] += len(rs) - len(taken)
        kept.extend(taken)
    return kept, dropped


def assign(records: list[Record], fracs: dict[str, float], group_by: str, seed: int) -> None:
    """Set `split` on every record. Groups never straddle a split (constraint C4).

    Greedy: largest group first, into whichever split is furthest below target on
    total count and positive count combined. Exact fractions are unreachable once
    whole groups have to stay together, so this minimises the shortfall instead.
    """
    groups: dict[str, list[Record]] = defaultdict(list)
    for r in records:
        groups[r.group if group_by == "project" else r.fid].append(r)

    total = len(records)
    total_pos = sum(r.label for r in records)
    target_n = {s: total * f for s, f in fracs.items()}
    target_pos = {s: total_pos * f for s, f in fracs.items()}
    n = dict.fromkeys(fracs, 0)
    pos = dict.fromkeys(fracs, 0)

    rng = random.Random(seed)
    keys = sorted(groups)
    rng.shuffle(keys)
    # Vulnerable functions are the scarce quantity, so groups carrying them are
    # placed while there is still freedom to place them; label-free groups then
    # fill the remaining counts. Ordering by size alone strands the positives.
    keys.sort(key=lambda k: (sum(r.label for r in groups[k]), len(groups[k])), reverse=True)

    def deficit(s: str) -> float:
        return (target_n[s] - n[s]) / target_n[s] + (target_pos[s] - pos[s]) / max(
            target_pos[s], 1.0
        )

    for k in keys:
        members = groups[k]
        scores = {s: deficit(s) for s in fracs}
        top = max(scores.values())
        candidates = [s for s, v in scores.items() if top - v < 1e-9]
        # A normalised deficit reads every split as equally empty at the start, so
        # the first and largest group would land on a coin toss. PrimeVul's linux
        # group is a fifth of the corpus and cannot be divided; tossed into val or
        # test it overshoots that split by 10pp and leaves it with no Juliet at
        # all. Absolute headroom is what distinguishes the splits in that tie.
        if len(candidates) > 1:
            room = max(target_n[s] - n[s] for s in candidates)
            candidates = [s for s in candidates if target_n[s] - n[s] >= room - 1e-9]
        # val and test share a target and so can still tie. Breaking that on the
        # seed is what makes the assignment depend on the seed at all; taking the
        # first key would send every such group to the same split.
        best = rng.choice(candidates)
        for r in members:
            r.split = best
        n[best] += len(members)
        pos[best] += sum(r.label for r in members)


def summarise(records: list[Record]) -> dict:
    """Per-split counts, class balance and per-dataset balance."""
    out: dict[str, dict] = {}
    for r in records:
        s = out.setdefault(
            r.split or "unassigned",
            {"n": 0, "pos": 0, "groups": set(), "by_dataset": {}},
        )
        s["n"] += 1
        s["pos"] += r.label
        s["groups"].add(r.group)
        d = s["by_dataset"].setdefault(r.dataset, {"n": 0, "pos": 0})
        d["n"] += 1
        d["pos"] += r.label
    for s in out.values():
        s["groups"] = len(s["groups"])
        s["pos_rate"] = round(s["pos"] / s["n"], 4)
        for d in s["by_dataset"].values():
            d["pos_rate"] = round(d["pos"] / d["n"], 4)
    return out


def write_splits(records: list[Record], fracs: dict[str, float], group_by: str, seed: int) -> dict:
    """Write splits.json. It is the record of the assignment and is never recomputed."""
    summary = summarise(records)
    assignments: dict[str, list[str]] = defaultdict(list)
    for r in records:
        assignments[r.split or "unassigned"].append(r.fid)

    payload = {
        "seed": seed,
        "fractions": fracs,
        "group_by": group_by,
        "summary": summary,
        "assignments": dict(assignments),
    }
    SPLITS_JSON.parent.mkdir(parents=True, exist_ok=True)
    SPLITS_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return summary
