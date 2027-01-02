"""Matched evidence with close dates and with or without a recorded lookup."""

import sys
from dataclasses import replace
from functools import cache
from itertools import product
from pathlib import Path

import dense_three_observation_order as dev
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROOT = dev.ROOT / "alignment"
p = isolated(dev.source)
p.ROOT, p.SCRIPT = ROOT, SCRIPT
p.REF, p.DEST = ROOT / "direct.json", ROOT / "long.json"
p.direct.REF, p.direct.SCRIPT, p.long.SCRIPT, p.long.DEST = (
    p.REF,
    SCRIPT,
    SCRIPT,
    p.DEST,
)
TRAIN, TEST = 768, 384


def examples(names, held):
    if len(names) != 36 or len({s for group in names for s in group}) != 108:
        raise ValueError("Changed family bank")
    rows = []
    system = p.source.data.d.c.s.base.source.e.SYSTEM
    for i, group in enumerate(names[24:] if held else names[:24]):
        name = group[1]
        # Keep year and first month digit fixed. Only one digit distinguishes dates.
        year = 1998 + i if held else 1970 + i
        dates = [f"{year}-0{1 + i % 4}", f"{year}-0{5 + (i + 1) % 5}"]
        if i % 2:
            dates.reverse()
        threshold = 53 + (5 * i + 3 * held) % 30 + i % 3
        span = 2 + (i // 3) % 3
        values = [f"{(threshold + sign * span) / 10:.1f}" for sign in (-1, 1)]
        card = 430 + i + 100 * held
        description = (
            "Maximum magnitude"
            if i % 3 == 0
            else ("Peak magnitude" if not held else "Highest magnitude")
        )
        evidence = [
            f"USGS {dates[k]}. {description} {values[k]}. Event us{415 + 2 * i + k}."
            for k in (0, 1)
        ]
        for echo, unit, order, side, above in product(range(2), repeat=5):
            op = ("at least", "less than")[side]
            amount = ("magnitude " if unit else "") + f"{threshold / 10:.1f}"
            if held:
                question = f"For the month shown on the {name} exhibit's card, was the strongest earthquake worldwide {op} {amount}?"
            else:
                question = f"Check the {name} exhibit. Was the peak earthquake strength during its sample month {op} {amount}?"
            date = dates[above]
            lines = [
                question,
                f"Action FACT {name}",
                f"{name} exhibit. Sample month {date}. Catalog card {card}.",
            ]
            if echo:
                lines.append(f"Action WEB {date}")
            lines.extend(
                [
                    evidence[order],
                    evidence[1 - order],
                    "Lookups remaining: 0. Next action?",
                ]
            )
            sign = "YES" if side != above else "NO"
            rows.append(
                {
                    "system": system,
                    "user": "\n".join(lines),
                    "subject": i,
                    "unit": unit,
                    "echo": echo,
                    "order": order,
                    "above": above,
                    "side": side,
                    "cutoff": threshold,
                    "gold": f"{sign} {card} {values[above]}",
                }
            )
    return validate(rows, held)


def validate(rows, held):
    if len(rows) != (TEST if held else TRAIN) or len({q["user"] for q in rows}) != len(
        rows
    ):
        raise ValueError("Missing calendar comparisons")
    for i, q in enumerate(rows):
        if tuple(
            q[k] for k in ("subject", "echo", "unit", "order", "side", "above")
        ) != (i // 32, i // 16 % 2, i // 8 % 2, i // 4 % 2, i // 2 % 2, i % 2):
            raise ValueError("Unpaired calendar design")
        s = q["user"].splitlines()
        mate = rows[i ^ 1]["user"].splitlines()
        dates = [line.split()[1].rstrip(".") for line in s[-3:-1]]
        target = dates[q["order"] ^ q["above"]]
        answer, card, value = q["gold"].split()
        if (
            len(s) != 6 + q["echo"]
            or dates[0][:-1] != dates[1][:-1]
            or dates[0] == dates[1]
            or f"month {target}. Catalog card {card}." not in s[2]
            or (
                q["echo"]
                and (
                    s[3] != "Action WEB " + target
                    or s[:3] + s[4:] != rows[i ^ 16]["user"].splitlines()
                )
            )
            or not any(
                target in line and f"magnitude {value}." in line for line in s[-3:-1]
            )
            or (round(float(value) * 10) > q["cutoff"]) != q["above"]
            or answer != ("YES" if q["above"] != q["side"] else "NO")
            or mate[:2] + mate[-3:] != s[:2] + s[-3:]
            or sum(a != b for a, b in zip(s[2], mate[2], strict=True)) != 1
            or s[:-3] + s[-3:-1][::-1] + s[-1:] != rows[i ^ 4]["user"].splitlines()
            or s[1:] != rows[i ^ 2]["user"].splitlines()[1:]
        ):
            raise ValueError("Unmatched evidence")
    return rows


@cache
def panel(held=True):
    return examples(p.source.data.checked()["names"], held)


p.panel = panel
original = p.config


def spec(training):
    return {**original(training), "driver_source": checksum(dev.source.SCRIPT)}


p.config = p.direct.config = spec


def jobs():
    for j in p.jobs():
        yield replace(j, key=j.key.replace("mobile-teacher-", "calendar-teacher-"))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        ROOT.mkdir(parents=True, exist_ok=True)
        {"direct": p.run_direct, "long": p.long.run}[sys.argv[1]]()
