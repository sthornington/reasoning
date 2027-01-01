"""Validate a tool call that begins with a decoded space token.

Only evidence projection variants use this replay. The command parser trims
outer spaces. Keep all raw first tokens in the opening-choice diagnostics.
"""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_presence_split as split
import dense_three_presence_trial as trial
from binding_portable import checksum

SCRIPT = Path(__file__)
SPACE = 1032


def source_token(kind, tokens, text, source):
    if kind not in source or tokens[0] == source[kind]:
        return tokens[0]
    # In the native decoder this token represents two initial spaces.
    if (
        len(tokens) < 3
        or tokens[-1] != 2
        or tokens[0] != SPACE
        or tokens[1] != source[kind]
        or not text.startswith("  " + {"web": "WEB", "facts": "FACT"}[kind] + " ")
    ):
        raise ValueError("Unexplained source prefix")
    return tokens[1]


def checked_openings(engine, arm, mode, traces, data):
    normalized = []
    originals = {}
    for (label, bench), trace in zip(engine.s.PANELS, traces, strict=True):
        n = len(bench.panel())
        ids, items, _, _ = engine.collect(engine.batches(arm, label, 0), n)
        actions = []
        for (prompt, token, cached, computed), row, p, (tokens, text) in zip(
            trace[:n], data[label]["rows"], ids, items, strict=True
        ):
            if prompt != p or tokens[0] != token:
                raise ValueError("Inconsistent first reply")
            kind = row["actions"][0][0]
            value = source_token(kind, tokens, text, engine.s.source.SOURCE)
            if token != value:
                originals[tuple(prompt)] = token
            actions.append([prompt, value, cached, computed])
        normalized.append(actions + trace[n:])
    valid = engine.s.validate(mode, normalized, data)
    return [(p, originals.get(tuple(p), token), cached) for p, token, cached in valid]


FAMILIES = {
    "split": (split, (split.VALUE,)),
    "presence": (trial, trial.edit.ORDER[1:-1]),
}


@cache
def stage(family, arm):
    driver, variants = FAMILIES[family]
    original = driver.sessions()
    if arm not in variants:
        return original
    revised = driver.sessions.__wrapped__()
    revised.s = SimpleNamespace(**vars(original.s))
    revised.s.validate = lambda mode, traces, data: checked_openings(
        original, arm, mode, traces, data
    )
    cfg = revised.config
    revised.config = lambda key: {**cfg(key), "opening_audit": checksum(SCRIPT)}
    return revised


def sessions(family="split"):
    driver, _ = FAMILIES[family]

    def checked(arm, file=None):
        return stage(family, arm).checked(arm, file)

    return SimpleNamespace(marker=driver.sessions().marker, checked=checked)


def jobs(family="split"):
    from campaign import Work

    driver, variants = FAMILIES[family]
    for job in driver.jobs():
        if job.marker in {driver.sessions().marker(a) for a in variants}:
            arm = job.command[-1]
            if arm not in variants or job.marker != driver.sessions().marker(arm):
                raise ValueError("Unknown projection trial")
            yield Work(
                job.key,
                job.marker,
                (*job.command[:-3], SCRIPT.name, family, arm),
                job.requires,
            )
        else:
            yield job


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        family, arm = sys.argv[1:]
        if arm not in FAMILIES[family][1]:
            raise ValueError("Not a projection trial")
        stage(family, arm).run(arm)
