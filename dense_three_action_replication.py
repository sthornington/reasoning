"""Independent paired replication, plus a third previously unused form of each task."""

import re
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_action_port as m
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest

SCRIPT = Path(__file__)
t, p, n, fit = m.t, m.p, m.n, m.fit
q = t.q
ROOT = m.ROOT / "replication"
FIRST, AGAIN, NEW = TEST = ("replication", "rephrased", "third")
SEED = 923871
ARMS = (fit.BASE, fit.POOL, fit.JOINT, fit.SHAM, fit.RESET)


def change(r):
    u = r.user
    if r.skill == q.MATH:
        u = (
            u.replace("A rack holds", "A store has")
            .replace("A player takes away", "A customer buys")
            .replace("tiles", "buttons")
            .replace("Are at least", "Are there still at least")
        )
    elif r.skill == q.ORDER:
        u = (
            u.replace("finishes before", "precedes")
            .replace("finishes after", "follows")
            .replace("finish before", "precede")
        )
    elif r.skill == q.RIDDLE:
        u = u.replace(
            "Exactly one of these three statements is true.",
            "One clue is accurate and the other two are false.",
        ).replace("contains a key", "holds a key")
    elif r.skill == q.GRID:
        u = u.replace(
            "Each grid uses / between rows.", "Slashes separate the rows."
        ).replace(
            "One fixed rotation or reflection, possibly the identity",
            "A single rotation or reflection (including a rotation by zero degrees)",
        )
    elif r.skill in (q.READ, q.SEARCH):
        u = (
            u.replace("Use only revision", "Consult only revision")
            .replace(
                "Permit the load if the recorded weight is at most",
                "The weight limit, inclusive, is",
            )
            .replace(
                "If that revision is unavailable, answer UNKNOWN.",
                "Return UNKNOWN for a missing revision.",
            )
        )
        if r.skill == q.SEARCH:
            u = re.sub(
                r"Register ([AB]) serves (\w+)\. Register ([AB]) serves (\w+)\.",
                r"Records for \4 are in register \3. Records for \2 are in register \1.",
                u,
            )
    elif r.skill == q.PLAY:
        u = re.sub(
            r"Only scanner (.) works. Scanner (.) loses the game.",
            r"Avoid scanner \2. Scanner \1 is the sole working one.",
            u,
        )
    if u == r.user:
        raise ValueError("Missing new wording")
    return r._replace(user=u)


@cache
def panel(s):
    if s == FIRST:
        return q.build(SEED)
    if s == AGAIN:
        return q.validate([p.reword(k) for k in panel(FIRST)])
    if s == NEW:
        return q.validate([change(k) for k in panel(FIRST)])
    raise ValueError("Unknown replication panel")


@cache
def requests(s):
    return p.all_requests(panel(s))


@cache
def validate():
    rows = [requests(s) for s in TEST]
    old = {x for s in (p.TRAIN, *p.TEST) for x in p.all_requests(p.panel(s))}
    new = {x for v in rows for x in v}
    if any(len(u) != 384 for u in rows) or len(new) != 1152 or old & new:
        raise ValueError("Overlap with previous work")
    for r1, r2, r3 in zip(*(panel(s) for s in TEST), strict=True):
        if any(r._replace(user=r1.user) != r1 for r in (r2, r3)):
            raise ValueError("Target changed")
    return digest(
        [rows, checksum(q.SCRIPT), checksum(p.SCRIPT), checksum(m.e.cap.SCRIPT), SEED]
    )


@cache
def capture():
    obj = isolated(m.e.cap)
    obj.ROOT = ROOT / "cpu"
    obj.SCRIPT = SCRIPT
    obj.panel = SimpleNamespace(
        SCRIPT=SCRIPT, ALL=TEST, requests=requests, validate=validate, p=p
    )
    return obj


@cache
def reference(s):
    if s not in TEST:
        raise ValueError("Invalid teacher panel")
    obj = isolated(p.ref)
    obj.ROOT = ROOT / "teacher" / s
    obj.panel = SimpleNamespace(
        SCRIPT=SCRIPT,
        panel=lambda: panel(s),
        first=q.first,
        advance=q.advance,
        score=q.score,
    )
    orig = obj.config

    def config(mode):
        return {**orig(mode), "split": s, "prompts": validate()}

    obj.config = config
    return obj


def job():
    from campaign import Work

    return Work(
        "portable-replication-trace",
        capture().marker(NEW),
        ("flock", ".local/action-prefix.lock", "python3", "-Bu", SCRIPT.name),
        (m.marker(fit.RESET),),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        validate()
        m.checked(fit.RESET)
        capture().ROOT.mkdir(parents=True, exist_ok=True)
        capture().run()
