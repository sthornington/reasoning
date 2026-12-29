"""Refresh the live recovery tables without scanning every unrelated historical run."""

import sys
import time
from pathlib import Path

import rule_recover_report as recovery

START = "### Can intact activations rescue a reduced model’s next decision?"
END = "### Which successes changed with each additional cut or repair?"
CURRICULUM = "### Did the training changes recover the same teacher decisions?"


def completed(folder):
    # Only completed records count. Running decodes can update temporary files
    # many times before a single new decision is ready to be checked.
    return {
        p: p.stat().st_mtime_ns
        for p in folder.rglob("*.json")
        if "." not in p.stem and p.is_file()
    }


def recent(folder, now):
    times = completed(folder).values()
    if times and now - max(times) < 900 * 10**9:
        return f"{len(times)}-{max(times)}"
    return ""


def replace_section(previous, lines):
    if not lines or lines[0] != START or END in lines:
        raise ValueError("Unexpected recovery section")
    old = previous.splitlines()
    if old.count(START) != 1 or old.count(END) != 1:
        raise ValueError("Ambiguous recovery boundaries")
    i, j = old.index(START), old.index(END)
    if i >= j:
        raise ValueError("Reversed boundaries")
    prior = old[i:j]
    if any(lines.count(h) != 1 for h in prior if h.startswith("### ")):
        raise ValueError("Missing or repeated results")
    if sum(x.startswith("|") for x in prior) > sum(x.startswith("|") for x in lines):
        raise ValueError("Incomplete recovery tables")
    return (
        "".join(previous.splitlines(keepends=True)[:i])
        + "\n".join(lines).rstrip()
        + "\n\n"
        + "".join(previous.splitlines(keepends=True)[j:])
    )


def generate(previous, records, published):
    # A decode can finish more quickly than rechecking both reduced models.
    # Rebuild every changing table, keeping only the verified earlier material.
    active = recovery.rule_anchor_report
    changed = [p for p, stamp in records.items() if stamp > published]
    roots = (
        active.anchor.ROOT,
        recovery.holdout.ROOT,
        recovery.rule_transfer_work.ROOT,
    )
    # Staged adapters live alongside the older depth studies. Only these
    # specific records are rebuilt by the tail of the report.
    stage = recovery.trial
    staged = {stage.fit.marker("sequence4", "stage")}
    staged.update(
        stage.marker("sequence4", name, panel)
        for name in (*stage.fit.FAMILIES["stage"], stage.ROLLBACK["stage"])
        for panel in (stage.live.PANELS if name in stage.BACK else stage.PANELS)
    )
    if (
        changed
        and all(
            p in staged or any(p.is_relative_to(root) for root in roots)
            for p in changed
        )
        and active.anchor.DONE.exists()
    ):
        part = active.intact()
        if part and part[0] in previous:
            old = previous.splitlines()
            i, j = old.index(START), old.index(part[0])
            if i < j < old.index(END):
                prefix = old[i:j]
                if any(p.is_relative_to(recovery.holdout.ROOT) for p in changed):
                    locked = recovery.holdout.report()
                    if not locked or prefix.count(CURRICULUM) != 1:
                        return recovery.report()
                    stop = prefix.index(CURRICULUM)
                    start = prefix.index(locked[0]) if locked[0] in prefix else stop
                    if start > stop:
                        return recovery.report()
                    prefix = prefix[:start] + locked + prefix[stop:]
                return prefix + part + recovery.rule_transfer_work.report()
    return recovery.report()


def refresh(root):
    import inquiry_report
    from route_revision import report_identifiers

    initial = inquiry_report.versions(root)
    records = completed(recovery.m.ROOT)
    path = root / "reports" / "cognition.md"
    previous = path.read_text()
    with report_identifiers():
        lines = generate(previous, records, initial[path])
    # The same run contributes to deployment, skill and comparison tables.
    # If it finished midway through, render all three from the next snapshot.
    if records != completed(recovery.m.ROOT):
        raise SystemExit(
            "Recovery results changed during validation. Retry this refresh."
        )
    updated = replace_section(previous, lines)
    changed = {"cognition": updated} if updated != previous else {}
    inquiry_report.save_refresh(root, initial, changed)
    print("Validated recovery tables", len(lines), "lines", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--recent"]:
        print(recent(recovery.m.ROOT, time.time_ns()))
    elif not sys.argv[1:]:
        refresh(Path.cwd())
    else:
        raise SystemExit("Unsupported arguments")
