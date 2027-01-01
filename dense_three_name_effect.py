"""Remove crossed name effects one at a time at the input to the delivery circuit."""

import math
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_roles as roles
import dense_three_tail_export as prior
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
ROOT = prior.ROOT / "name"
PANEL, MODEL = prior.NEW, prior.fit.BOOST
DROP, ROLE, BOTH, SHAM, RESET = ORDER = (
    "debiased",
    "no_selection",
    "both",
    "permuted",
    "undo",
)
control, logic = roles.control, roles.logic


def decomposition(qs, signals):
    """Regress the signal on orthogonal +/- name and name by number-difference contrasts."""
    triples = roles.project(qs, signals)
    by = defaultdict(list)

    def key(q):
        return q.kind, q.world, q.limit, q.direction, q.code

    for q, s in zip(qs, signals, strict=True):
        by[key(q)].append((1 - 2 * q.query) * s)
    biases = {k: math.fsum(v) / 8 for k, v in by.items()}
    out = []
    for q, (_, _, role) in zip(qs, triples, strict=True):
        kind, w, lim, d, code = key(q)
        shift = biases[(kind, (w + 1) % 8, lim, d, code)]
        sign = 1 - 2 * q.query
        out.append((sign * biases[key(q)], role, sign * shift))
    return out


def patch(arm, signal, parts):
    bias, role, wrong = parts
    correction = {DROP: bias, ROLE: role, BOTH: bias + role, SHAM: wrong, RESET: 0}
    return signal - correction[arm]


@cache
def source():
    z = prior.stage(PANEL)
    z.checked(PANEL, prior.fit.RESET)
    return z.checked(PANEL, MODEL)[:2]


@cache
def requests(arm):
    tokens = prior.stage(PANEL).requests(PANEL)
    if arm == RESET:
        return tokens
    signal = source()[1]
    parts = decomposition(prior.fresh.questions(), signal)
    return [
        [1, logic.WORD.unpack(logic.FLOAT.pack(patch(arm, s, p)))[0], *seq[2:]]
        for seq, s, p in zip(tokens, signal, parts, strict=True)
    ]


def verify(arm, result, original, qs):
    if result[1] != original[1] or (arm == RESET and result[0] != original[0]):
        raise ValueError("Wrong signal or unsuccessful rollback")
    for q, new, old in zip(qs, result[0], original[0], strict=True):
        if new != old and (
            new[0][0] == old[0][0] or (arm == ROLE and q.left == q.right)
        ):
            raise ValueError(
                "Unexpected change to unchanged first token or inactive condition"
            )


@cache
def stage(arm):
    if arm not in ORDER:
        raise ValueError("Unknown name effect")
    z = isolated(control)
    z.ROOT, z.ARMS, z.CROSS, z.cases = ROOT, {PANEL: ORDER}, PANEL, prior.fresh.panel()
    z.gain = SimpleNamespace(**vars(control.gain))
    z.gain.adapter = lambda _: MODEL
    z.gain.head = lambda _: prior.stage(PANEL).gain.head(MODEL)
    z.fit = prior.fit
    z.requests = lambda panel: requests(arm)
    z.spec = lambda name: {
        **prior.stage(PANEL).spec(MODEL),
        "change": name,
        "intervention": checksum(SCRIPT),
        "basis": checksum(roles.SCRIPT),
        "measured": read(prior.marker(PANEL, MODEL))["digest"],
    }
    check = z.checked

    @cache
    def checked(panel, name, file=None):
        if panel != PANEL or name != arm:
            raise ValueError("Incorrect replay")
        result = check(panel, name, file)
        verify(arm, result, source(), z.cases.questions())
        if arm == BOTH:
            ref = stage(DROP).checked(panel, DROP)[0]
            if any(
                a != b and q.left == q.right
                for q, a, b in zip(z.cases.questions(), result[0], ref, strict=True)
            ):
                raise ValueError("Changed a group with no selective contribution")
        return result

    z.checked = checked
    return z


def marker(arm):
    return stage(arm).marker(PANEL, arm)


def jobs():
    from campaign import Work

    deps = [prior.marker(PANEL, prior.fit.RESET), control.runner.BUILD]
    for arm in ORDER:
        yield Work(
            "name-effect-" + arm,
            marker(arm),
            (*control.t.j.c.d.job().command[:-2], SCRIPT.name, arm),
            tuple(deps),
        )
        deps.append(marker(arm))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        stage(arm).run(PANEL, arm)
