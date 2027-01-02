"""Unfitted two versus three-record tests with an independently positioned distractor."""

import sys
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_calendar_panel as reference
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = reference.ROOT / "distractor"
p = isolated(reference.dev.source)
p.ROOT, p.SCRIPT = ROOT, SCRIPT
p.REF, p.DEST = ROOT / "direct.json", ROOT / "long.json"
p.direct.REF, p.direct.SCRIPT, p.long.SCRIPT, p.long.DEST = (
    p.REF,
    SCRIPT,
    SCRIPT,
    p.DEST,
)
TEST = p.TEST = 192


def examples(names):
    if len(names) != 36 or len({v for group in names for v in group}) != 108:
        raise ValueError("Changed name bank")
    rows = []
    for i, group in enumerate(names[24:]):
        name = group[2]
        card = 670 + i
        threshold = 58 + (7 * i + 3) % 25
        year = 2011 + i
        dates = [f"{year}-0{d}" for d in (1 + i % 3, 7 + i % 3, 4 + i % 3)]
        if i % 2:
            dates[:2] = dates[:2][::-1]
        mag = [f"{(threshold + j) / 10:.1f}" for j in (-2, 3, 5 if i % 2 else -4)]
        records = [
            f"USGS {d}. Maximum magnitude {m}. Event us{721 + i * 3 + k}."
            for k, (d, m) in enumerate(zip(dates, mag, strict=True))
        ]
        for extra, order, side, above in product(range(2), repeat=4):
            op = ("at least", "less than")[side]
            lines = [
                f"Using the month on the {name} exhibit's card, was the strongest earthquake worldwide {op} {threshold / 10:.1f}?",
                f"Action FACT {name}",
                f"{name} exhibit. Sample month {dates[above]}. Catalog card {card}.",
                records[order],
                records[1 - order],
                "Lookups remaining: 0. Next action?",
            ]
            if extra:
                lines.insert(3 + i % 3, records[2])
            answer = "YES" if side != above else "NO"
            rows.append(
                {
                    "system": p.source.data.d.c.s.base.source.e.SYSTEM,
                    "user": "\n".join(lines),
                    "subject": i,
                    "cutoff": threshold,
                    "above": above,
                    "side": side,
                    "order": order,
                    "extra": extra,
                    "gold": f"{answer} {card} {mag[above]}",
                }
            )
    return validate(rows)


def validate(rows):
    if len(rows) != TEST or len({q["user"] for q in rows}) != TEST:
        raise ValueError("Incomplete distractor study")
    for i, q in enumerate(rows):
        s = q["user"].splitlines()
        who, extra, order, side, above = (
            q[k] for k in ("subject", "extra", "order", "side", "above")
        )
        if (who, extra, order, side, above) != (
            i // 16,
            (i // 8) % 2,
            (i // 4) % 2,
            (i // 2) % 2,
            i % 2,
        ):
            raise ValueError("Missing cells")
        verdict, card, v = q["gold"].split()
        dates = [r.split()[1][:-1] for r in s[3:-1]]
        target = s[2].split("Sample month ")[1][:7]
        twin = rows[i ^ 1]["user"].splitlines()
        rev = rows[i ^ 4]["user"].splitlines()
        j = 3 + who % 3
        if (
            len(s) != 6 + extra
            or len(set(dates)) != 2 + extra
            or len({d[:6] for d in dates}) != 1
            or len({r.split("magnitude ")[1][:3] for r in s[3:-1]}) != 2 + extra
            or target not in dates
            or f"magnitude {v}." not in s[3 + dates.index(target)]
            or f"card {card}." not in s[2]
            or (round(float(v) * 10) > q["cutoff"]) != above
            or verdict != ("YES" if above != side else "NO")
            or s[:2] + s[3:] != twin[:2] + twin[3:]
            or sum(a != b for a, b in zip(s[2], twin[2], strict=True)) != 1
            or s[1:] != rows[i ^ 2]["user"].splitlines()[1:]
            or (
                extra
                and (
                    s[:j] + s[j + 1 :] != rows[i ^ 8]["user"].splitlines()
                    or q["gold"] != rows[i ^ 8]["gold"]
                )
            )
            or (
                not extra
                and (s[3:5] != rev[3:5][::-1] or dates[order ^ above] != target)
            )
        ):
            raise ValueError("Changed question or unmatched record")
    return rows


@cache
def panel():
    rows = examples(p.source.data.checked()["names"])
    old = {
        q["user"]
        for qs in (reference.panel(False), reference.dev.panel(), reference.panel())
        for q in qs
    }
    if any(q["user"] in old for q in rows):
        raise ValueError("Repeated history")
    return rows


p.panel = panel
old_config = p.config


def spec(training):
    return {**old_config(training), "generator": checksum(reference.dev.source.SCRIPT)}


p.config = p.direct.config = spec


def jobs():
    for j in p.jobs():
        yield replace(j, key=j.key.replace("mobile-teacher-", "subset-teacher-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        {"direct": p.run_direct, "long": p.long.run}[sys.argv[1]]()
