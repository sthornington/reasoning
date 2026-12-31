"""Separate loss of a legal first choice from failure to stop after answering."""

import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_scale_transfer as t
from binding_portable import checksum
from dense_channel_report import table
from followups import row
from width_study import read

j, c, s = t.j, t.c, t.s
SCRIPT = Path(__file__)
ROOT = t.ROOT / "stop"
EOS = 2
ORDER = t.ARMS[1:]
TOKENS = dict(zip(t.d.p.f.VOCAB, t.d.p.f.TOKENS, strict=True))


def options(q):
    return tuple(TOKENS[word] for word in s.CODES[q.code])


def extend(qs, seq):
    if len(qs) != len(seq) or not qs:
        raise ValueError("Expected matching questions")
    result = list(seq)
    for choice in (0, 1):
        result.extend(
            tokens + [options(q)[choice]] for q, tokens in zip(qs, seq, strict=True)
        )
    if len(set(map(tuple, result))) != 3 * len(qs) or any(len(u) > 512 for u in result):
        raise ValueError("Missing or repeated answer prefixes")
    return result


def inputs():
    z = t.student()
    z.checked(c.RESET)
    return {"held": extend(t.panel().study()[s.TEST], z.inputs()[s.TEST])}


@cache
def stage():
    z = j.d.previous.isolate(t.r)
    z.ROOT = ROOT
    z.ORDER = ORDER
    z.MODES = ORDER[1:-1]
    z.TOTAL = 3 * t.N
    z.REPEATS = tuple(range(0, z.TOTAL, 48))
    z.SPLITS = ("held",)
    z.origin = SimpleNamespace(inputs=inputs)
    z.deployment = t.deployment

    def cfg(m):
        return {
            "driver": checksum(SCRIPT),
            "recorder": checksum(t.r.SCRIPT),
            "native": c.trace.built(),
            "file": t.deployment(m)[1],
            "tokens": TOKENS,
            "eos": EOS,
            "panel": read(t.SEAL)["digest"],
            "control": read(t.student().marker(c.RESET))["digest"],
            "answers": read(t.student().marker(m))["digest"],
            "mode": m,
        }

    z.config = cfg
    return z


def jobs():
    from campaign import Work

    z = stage()
    deps = [t.student().marker(c.RESET), c.trace.BUILD]
    for m in ORDER:
        yield Work(
            "recipient-stop-" + m,
            z.marker(m),
            (*j.c.d.job().command[:-2], SCRIPT.name, m),
            tuple(deps),
        )
        deps.append(z.marker(m))


def metrics(qs, answers, winners, kinds):
    n = len(qs)
    if len(winners) != 3 * n:
        raise ValueError("Expected the two answer prefixes")
    totals = []
    for i, (q, (uid, text, length, done, _)) in enumerate(
        zip(qs, answers, strict=True)
    ):
        if uid != q.uid or not done and length != 24:
            raise ValueError("Wrong decoding panel")
        if q.kind not in kinds:
            continue
        yes, no = options(q)
        first = winners[i]
        right = first == TOKENS[q.answer]
        legal = first in (yes, no)
        stop_yes = winners[i + n] == EOS
        stop_no = winners[i + 2 * n] == EOS
        stop = first == yes and stop_yes or first == no and stop_no
        agree = done and TOKENS.get(text.strip().upper()) == first
        totals.append(
            (
                1,
                legal,
                right,
                stop,
                stop_yes,
                stop_no,
                stop_yes and stop_no,
                done,
                agree,
                not done,
                not done and legal,
                not done and right,
                not done and stop,
            )
        )
    if not totals:
        raise ValueError("No questions")
    return list(map(sum, zip(*totals, strict=True)))


def report():
    z = stage()
    if not z.marker(c.RESET).is_file():
        return []
    z.checked(c.RESET)
    qs = t.panel().study()[s.TEST]
    rows = []
    for m in ORDER[:-1]:
        answers = t.student().checked(m)["rows"]
        winners = list(map(c.trace.winner, z.checked(m)["rows"]))
        for kind in (*t.KINDS, "all"):
            kinds = t.KINDS if kind == "all" else (kind,)
            rows.append(
                row(
                    "fit" if m == c.BASE else m,
                    kind,
                    *metrics(qs, answers, winners, kinds),
                )
            )
    return [
        "**Did the model choose a valid answer before it ran out of tokens?** [Native replay](ACTIVATIONS.md#did-the-repair-disrupt-the-first-choice-or-stopping). Legal and Correct count unrestricted first tokens. Stop requires an immediate end token on a separate run including the chosen legal answer. Yes, No and Both check the two supplied options independently. Finished and Agree count server completions and matches with the native opening. The final three columns describe native predictions on server timeouts only.",
        "",
        *table(
            "File/Family/Asked/Legal/Correct/Stop/Yes/No/Both/Finished/Agree/Timeout/Legal/Correct/Stop",
            rows,
            2,
        ),
    ]


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        stage().run(sys.argv[1])
