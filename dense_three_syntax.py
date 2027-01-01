"""Hold the graph fixed and separate changes in the facts, query form and endpoint order."""

import random
import sys
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import dense_three_tangent_trial as selected
import dense_three_wording_fresh as known
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = selected.study.ROOT / "syntax"
READY = ROOT / "inputs.json"
FLIGHT, ROAD = PANELS = "flights", "roads"
TRAVEL, BACK, FRONT, REACH = KINDS = "travel", "back", "front", "reach"
panel = SimpleNamespace(FAMILIES=KINDS)
prior = known.prior
cross = isolated(prior)
cross.panel = panel
pairs = cross.pairs
N = 2 * prior.N
s = known.s
CORNERS = ((FLIGHT, TRAVEL, known.PLAIN), (ROAD, REACH, known.SHIFT))


def text(p, form, kind, names, values, states, order, query, direction):
    if p not in PANELS or form not in KINDS:
        raise ValueError("Unknown route variation")
    facts, ask, answer = known.describe(
        known.PLAIN if p == FLIGHT else known.SHIFT,
        kind,
        names,
        values,
        states,
        order,
        query,
        direction,
    )
    if kind != "route":
        return facts, ask, answer
    a, d = [
        names[3 * query + j].translate(str.maketrans("AMUWYZ", "BCDGPR"))
        for j in (0, 2)
    ]
    travel = "possible" if direction else "impossible"
    reach = "reachable" if direction else "unreachable"
    if form in (TRAVEL, BACK):
        order = f"from {a} to {d}" if form == TRAVEL else f"to {d} from {a}"
        ask = f"Is it {travel} to travel {order} using these {p}, allowing connections?"
    else:
        order = (
            f"From {a}, is {d} {reach}" if form == FRONT else f"Is {d} {reach} from {a}"
        )
        ask = f"{order} by following one or more of these {p}?"
    return facts, ask, answer


def section(p):
    start = PANELS.index(p) * prior.N
    return slice(start, start + prior.N)


@cache
def questions():
    result = []
    earlier = known.questions()
    for p in PANELS:
        part = []
        for form in KINDS:
            z = isolated(prior)
            z.SEED = known.SEED
            z.scenario = lambda *args, p=p, form=form: text(p, form, *args)
            for q in z.questions():
                if q.kind == "route":
                    part.append(
                        q._replace(
                            uid=p + "-" + form + "-" + q.uid,
                            kind=form,
                            group=q.group.replace("-route-", "-" + form + "-"),
                        )
                    )
        random.Random(155786).shuffle(part)
        pairs(part)
        result.extend(part)
    if (
        len(result) != N
        or len({q.uid for q in result}) != N
        or len({q.prompt for q in result}) != N
    ):
        raise ValueError("Incomplete factorial graph")
    if pairs(result[: prior.N]) != pairs(result[prior.N :]):
        raise ValueError("Mismatched facts")
    expected = {q.prompt: q.answer for q in earlier if q.kind == "route"}
    actual = {
        q.prompt: q.answer
        for p, k, _ in CORNERS
        for q in result[section(p)]
        if q.kind == k
    }
    if len(expected) != 768 or actual != expected:
        raise ValueError("Changed original controls")
    return result


def config():
    return {
        "script": checksum(SCRIPT),
        "old": read(known.READY)["digest"],
        "source": [
            checksum(z.SCRIPT) for z in (known, prior, selected, selected.source)
        ],
        "questions": digest([q.prompt for q in questions()]),
        "frozen": [read(selected.study.marker(c))["digest"] for c in selected.fit.CUTS],
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
    }


def pipeline():
    z = isolated(known)
    z.SCRIPT, z.ROOT, z.READY, z.N = SCRIPT, ROOT, READY, N
    z.config, z.questions = config, questions
    check = z.checked
    z.checked = lambda file=READY: check(file)
    return z


@cache
def checked(file=READY):
    seq = pipeline().checked(file)
    old = {
        q.prompt: ids
        for q, ids in zip(known.questions(), known.checked(), strict=True)
        if q.kind == "route"
    }
    fresh = {q.prompt: ids for q, ids in zip(questions(), seq, strict=True)}
    if (
        any(fresh[k] != ids for k, ids in old.items())
        or len(set(map(tuple, seq)) & set(map(tuple, known.checked()))) != 768
    ):
        raise ValueError("Wrong token overlap")
    return seq


def job():
    from campaign import Work

    return Work(
        "syntax-seal",
        READY,
        ("flock", ".local/budget-export.lock", "./run-block-cut", "--syntax"),
        (known.READY, *(selected.study.marker(c) for c in selected.fit.CUTS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:]:
            raise ValueError("Unexpected argument")
        for cut in selected.fit.CUTS:
            selected.checked(cut)
        pipeline().prepare()
        print("Verified matched prompts", len(checked()), flush=True)
