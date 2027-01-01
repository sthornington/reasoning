"""Seal two wordings of the same new worlds after all comparison rows are frozen."""

import sys
from functools import cache
from itertools import pairwise
from pathlib import Path

import dense_three_crossed as prior
import dense_three_relearn_fit as fitted
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
ROOT = fitted.ROOT.parent / "confirmation"
READY, DEST = ROOT / "sealed.json", ROOT / "teacher.json"
SEED = 94816371
PLAIN, SHIFT = PANELS = "replica", "reword"
N = 2 * prior.N
s = prior.s


def describe(panel, kind, names, values, states, order, query, direction):
    if panel not in PANELS:
        raise ValueError("Unknown wording")
    # Keep the same identifier length, without reusing any old entity.
    names = [name.translate(str.maketrans("AMUWYZ", "BCDGPR")) for name in names]
    facts, ask, answer = prior.scenario(
        kind, names, values, states, order, query, direction
    )
    if panel == PLAIN:
        return facts, ask, answer
    limit, taken, low, high = values
    start, end = names[3 * query], names[3 * query + 2]
    if kind in ("parcel", "inventory"):
        v = [(low, high)[state][j] for j, state in enumerate(states)]
        op = "at least" if direction else "below"
        if kind == "parcel":
            facts = f"Crate {names[0]} has a mass of {v[0]} kg. Crate {names[3]} has a mass of {v[1]} kg."
            ask = f"Is the mass of crate {start} {op} {limit} kg?"
            truth = v[query] >= limit
        else:
            counts = [x + taken for x in v]
            facts = (
                f"Bin {names[0]} contained {counts[0]} bolts. Bin {names[3]} contained {counts[1]} bolts. "
                f"Then {taken} bolts were taken out of each bin."
            )
            ask = f"Is the number of bolts still in bin {start} {op} {limit}?"
            truth = counts[query] >= limit + taken
    elif kind in ("order", "route"):
        edges = []
        for j, state in enumerate(states):
            x, y, z = names[3 * j : 3 * j + 3]
            if kind == "order":
                line = (x, y, z) if state else (z, y, x)
                edges.extend(pairwise(line))
            else:
                edges.extend([(x, y), (y, z) if state else (z, y)])
        edges = [edges[k] for k in order]
        truth = any(
            a == start and d == end and b == c for a, b in edges for c, d in edges
        )
        if kind == "order":
            facts = "Everyone finished at a different time. " + " ".join(
                f"{x} finished before {y}." for x, y in edges
            )
            op = "before" if direction else "after"
            ask = f"Did {start} finish {op} {end}?"
        else:
            facts = (
                "The only directed roads run "
                + ", ".join(f"from {x} to {y}" for x, y in edges)
                + "."
            )
            op = "reachable" if direction else "unreachable"
            ask = f"Is {end} {op} from {start} by following one or more of these roads?"
    else:
        raise ValueError("Unexpected family")
    if (truth == bool(direction)) != answer:
        raise ValueError("Different logical conditions")
    return facts, ask, answer


@cache
def questions():
    out = []
    for panel in PANELS:
        study = isolated(prior)
        study.SEED = SEED
        study.scenario = lambda *args, panel=panel: describe(panel, *args)
        out.extend(q._replace(uid=panel + "-" + q.uid) for q in study.questions())
    check_pairs(out)
    return out


def check_pairs(qs):
    n = prior.N
    if (
        len(qs) != N
        or len({q.uid for q in qs}) != N
        or len({q.prompt for q in qs}) != N
    ):
        raise ValueError("Repeated or missing prompts")
    if {q.prompt for q in qs} & {q.prompt for q in prior.questions()}:
        raise ValueError("Previously used question")
    if prior.pairs(qs[:n]) != prior.pairs(qs[n:]):
        raise ValueError("Mismatched wording order")
    for a, b in zip(qs[:n], qs[n:], strict=True):
        if a.answer != b.answer or a.uid != PLAIN + "-" + b.uid.removeprefix(
            SHIFT + "-"
        ):
            raise ValueError("Wording changed the target")


def section(panel):
    start = PANELS.index(panel) * prior.N
    return slice(start, start + prior.N)


def config():
    return {
        "driver": checksum(SCRIPT),
        "source": checksum(prior.SCRIPT),
        "seed": SEED,
        "prompts": digest([q.prompt for q in questions()]),
        "control": read(prior.READY)["digest"],
        "repairs": [read(fitted.marker(cut))["digest"] for cut in fitted.CUTS],
        "tokenizer": prior.previous.stock.base.config()["tokenizer"],
    }


@cache
def checked(file=READY):
    seq = prior.cut.parent.STORE.load(file, config())["inputs"]
    other = (
        prior.checked()
        + prior.previous.checked()
        + prior.previous.logic.inputs()
        + prior.previous.fit.paired.inputs()
        + prior.previous.stock.checked()
        + fitted.cap.inputs()
    )
    if (
        len(seq) != N
        or len(set(map(tuple, seq))) != N
        or set(map(tuple, seq)) & set(map(tuple, other))
        or any(
            x[:2] != [1, 17] or not 4 < len(x) < 488 or min(x) < 0 or max(x) >= 131072
            for x in seq
        )
    ):
        raise ValueError("Bad input or overlap with a previous panel")
    return seq


def prepare():
    if READY.exists():
        return checked()
    from transformers import AutoTokenizer

    ROOT.mkdir(exist_ok=True, parents=True)
    for cut in fitted.CUTS:
        fitted.checked(cut)
    enc = prior.previous.stock.base.prior.data.span.c.s
    tok = AutoTokenizer.from_pretrained(
        enc.tokenizer_path(), local_files_only=True, fix_mistral_regex=True
    )

    def encode(q):
        return enc.base.transfer.encode(
            tok, {"user": q.prompt, "system": s.SYSTEM, "gold": q.answer}
        )[0]

    ids = [encode(q) for q in questions()]
    if ids != [encode(q._replace(answer="hidden")) for q in questions()]:
        raise ValueError("Answer reached the model input")
    prior.cut.parent.STORE.save(READY, config(), {"inputs": ids}, checked)
    print("Sealed independent paired prompts", len(checked()))


@cache
def reference():
    z = isolated(prior.previous.direct)
    z.SCRIPT, z.DEST, z.cases = SCRIPT, DEST, sys.modules[__name__]
    return z.reference()


def jobs():
    from campaign import Work

    yield Work(
        "confirm-inputs",
        READY,
        (
            "flock",
            ".local/budget-export.lock",
            "./run-block-cut",
            "--confirmation",
            "seal",
        ),
        (prior.READY, *(fitted.marker(cut) for cut in fitted.CUTS)),
    )
    yield Work(
        "confirm-direct",
        DEST,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, "teacher"),
        (READY,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        (arm,) = sys.argv[1:]
        if arm == "seal":
            prepare()
        elif arm == "teacher":
            reference().run()
        else:
            raise ValueError("Unknown confirmation stage")
