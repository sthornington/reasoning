"""Refresh completed numerical interventions without revalidating unrelated archives."""

import sys
import time
from collections import Counter
from functools import cache
from pathlib import Path

import dense_card_joint_report as joint
import dense_card_numbers_report as numbers
import dense_card_report as card
import dense_five_rule_report as following
import dense_number_boundary_report as boundary
import dense_number_report as physical
import dense_operand_axis_report as axes
import dense_pair_budget as short

SECTIONS = (card, joint, numbers, physical, boundary, axes, short)


def recent(root, now):
    times = [
        p.stat().st_mtime_ns
        for p in root.rglob("*.json")
        if p.is_file() and "." not in p.stem
    ]
    if times and now - max(times) < 1800 * 10**9:
        return f"{len(times)}-{max(times)}"
    return ""


def replace(previous, lines, start, end):
    if (
        not lines
        or lines[0] != start
        or previous.splitlines().count(start) != 1
        or previous.splitlines().count(end) != 1
        or any(s.startswith("#") for s in lines[1:])
    ):
        raise ValueError("Unrecognized numerical section")
    i, j = previous.index(start), previous.index(end)
    if i >= j or previous[i:j].count("\n#"):
        raise ValueError("Changed numerical boundaries")

    def tables(entries):
        return Counter(s for s in entries if s.startswith("|"))

    if tables(previous[i:j].splitlines()) - tables(lines):
        raise ValueError("Missing or changed measurements")
    for para in "\n".join(lines).split("\n\n"):
        if para.startswith("|") and len({s.count("|") for s in para.splitlines()}) != 1:
            raise ValueError("Malformed numeric table")
    return previous[:i] + "\n".join(lines).rstrip() + "\n\n" + previous[j:]


def refresh(root, selected=()):
    import inquiry_report
    from dense_report import teacher
    from route_revision import report_identifiers

    initial = inquiry_report.versions(root)
    text = (root / "reports/cognition.md").read_text()
    original = text
    needs_teacher = cache(teacher)
    if set(selected) - {m.__name__ for m in SECTIONS}:
        raise ValueError("Unknown numerical study")
    with report_identifiers():
        for i, m in enumerate(SECTIONS):
            if selected and m.__name__ not in selected:
                continue
            end = SECTIONS[i + 1] if i + 1 < len(SECTIONS) else following
            part = m.report(needs_teacher) if m in (card, physical) else m.report()
            text = replace(text, part, m.TITLE, end.TITLE)
            print("Verified", m.TITLE, flush=True)
    inquiry_report.save_refresh(
        root, initial, {"cognition": text} if original != text else {}
    )


if __name__ == "__main__":
    if sys.argv[1:] == ["--recent"]:
        print(recent(card.u.ROOT, time.time_ns()))
    else:
        refresh(Path.cwd(), sys.argv[1:])
