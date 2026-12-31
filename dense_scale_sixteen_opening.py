"""Diagnose first choices, two-option preferences and stopping at equal size."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_sixteen_order_trial as extra
import dense_scale_stop as prior
import dense_scale_transfer_report as scores
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

base = extra.original
c, t, j = prior.c, prior.t, prior.j
SCRIPT = Path(__file__)
ORDER = (c.BASE, *base.d.ARMS, *extra.d.ARMS, c.RESET)
START = "**Does the correct option survive behind malformed answers?**"


def trial(m):
    if m in (c.BASE, c.RESET):
        return t.student()
    if m in base.d.ARMS:
        return base.sealed()
    if m in extra.d.ARMS:
        return extra.sealed()
    raise ValueError("Unknown file")


def deployment(m):
    return trial(m).t.deployment(m)


def config(m):
    z = trial(m)
    return {
        "driver": checksum(SCRIPT),
        "original": checksum(prior.SCRIPT),
        "recorder": checksum(t.r.SCRIPT),
        "native": c.trace.built(),
        "file": deployment(m)[1],
        "tokens": prior.TOKENS,
        "eos": prior.EOS,
        "panel": read(t.SEAL)["digest"],
        "control": read(z.marker(c.RESET))["digest"],
        "answers": read(z.marker(m))["digest"],
        "reference": read(prior.stage().marker(c.RESET))["digest"],
        "mode": m,
    }


@cache
def stage():
    z = j.d.previous.isolate(prior).stage()
    z.ROOT = base.d.ROOT / "opening"
    z.ORDER = ORDER
    z.MODES = ORDER[1:-1]
    z.deployment = deployment
    z.config = config
    return z


def jobs():
    from campaign import Work

    z = stage()
    deps = [
        prior.stage().marker(c.RESET),
        c.trace.BUILD,
        base.sealed().marker(c.RESET),
        extra.sealed().marker(c.RESET),
    ]
    for m in ORDER:
        yield Work(
            "sixteen-opening-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(z.marker(m))


def checked(m):
    data = stage().checked(m, verify=True)
    if (
        m in (c.BASE, c.RESET)
        and data["hash"] != prior.stage().checked(m, verify=True)["hash"]
    ):
        raise ValueError("Unchanged compact capture did not reproduce")
    return data


def decode(q, record, unrestricted):
    tokens = c.trace.x.TARGETS
    if unrestricted:
        best = c.trace.winner(record)
        return next((opt for opt, idx in prior.TOKENS.items() if idx == best), "")
    a, b = t.s.CODES[q.code]
    x, y = (record[tokens.index(prior.TOKENS[v])] for v in (a, b))
    return a if x > y else b if y > x else ""


def report():
    z = stage()
    if not z.marker(c.RESET).is_file():
        return []
    checked(c.RESET)
    qs = t.panel().study()[t.s.TEST]
    gold = scores.score(qs, t.teacher().checked(t.s.TEST)["rows"], t.KINDS)
    rows, changes, stops = [], [], []
    for m in ORDER[:-1]:
        label = "fit" if m == c.BASE else m
        rec = checked(m)
        data = rec["rows"]
        answers = trial(m).checked(m)["rows"]
        counts = prior.metrics(qs, answers, list(map(c.trace.winner, data)), t.KINDS)
        stops.append(row(label, *counts[:9], f"{rec['seconds']:.2f}"))
        results = {"server": scores.score(qs, answers, t.KINDS)}
        for method in ("first", "options"):
            predictions = [
                (q.uid, decode(q, v, method == "first"), 1, True, None)
                for q, v in zip(qs, data[: len(qs)], strict=True)
            ]
            results[method] = scores.score(qs, predictions, t.KINDS)
        for method, (metrics, sets) in results.items():
            rows.append(
                row(
                    label,
                    method,
                    *metrics,
                    *(len(sets[k] & gold[1][k]) for k in ("answer", "reversal")),
                )
            )
        for a, b in (("server", "first"), ("first", "options"), ("server", "options")):
            for unit, values in scores.movements(results, a, b, gold):
                if unit in ("answer", "reversal"):
                    changes.append(row(label, a, b, unit, *values))
    return [
        START
        + " [Protocol](ACTIVATIONS.md#does-a-model-with-lower-local-error-still-prefer-the-right-answer). Server scores independent replies. First scores the native unrestricted first token. Options inspects the two legal logits, counting ties as invalid. Only Server contributes to autonomous performance. Right and Wrong count premise pairs with both choices right or both wrong. Kept and Pairs count successes in common with the teacher.",
        "",
        *table(
            "File/Method/Asked/Valid/Correct/Right/Wrong/Both/Complete/Kept/Pairs",
            rows,
            2,
        ),
        "Changes in overlap with the teacher on the same prompts.",
        "",
        *table(
            "File/From/To/Unit/Teacher/Before/After/Shared/Gained/Lost/Neither",
            changes,
            4,
        ),
        "Stop counts immediate endings after the model’s first legal choice. Yes and No supply each option independently. Both requires stopping after either. Finished counts completed server replies. Agree requires a finished reply matching the native first choice. Seconds include native replay of all three conditions.",
        "",
        *table(
            "File/Asked/Legal/Correct/Stop/Yes/No/Both/Finished/Agree/Seconds", stops, 1
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        m = sys.argv[1]
        stage().run(m)
        checked(m)
