"""Freeze the gate comparison before drawing a new 120B panel."""

import sys
from functools import cache
from pathlib import Path

import dense_scale_lookup_trial as lookup
import dense_scale_transfer_report as scoring
import dense_three_gain as gain
from binding_portable import checksum
from width_study import read

g, j = gain.g, gain.j
previous = g.w.r.v
t = previous.t
c = t.c
SCRIPT = Path(__file__)
ROOT = gain.ROOT / "confirm"
CHOICE, SEAL = ROOT / "files.json", ROOT / "seed.json"
MIDDLE = "middle"
PRIMARY, REVERSE = "suppressed", "reversed"
SELECTED, INVERSE, MID = "selected", "opposite", "midpoint"
ARMS = (t.REF, MIDDLE, c.BASE, PRIMARY, REVERSE, MID, SELECTED, INVERSE, c.RESET)
PAIRS = {
    1: (g.RAW, g.FLIP),
    **{k: ("plus" + str(k), "minus" + str(k)) for k in (4, 16, 64)},
}


def select(scores):
    eligible = []
    for k, (left, right) in PAIRS.items():
        a, b = scores[left], scores[right]
        if len(a) != 2 or len(b) != 2 or any(len(row) != 4 for row in [*a, *b]):
            raise ValueError("Missing development panel")
        if min(row[0] for row in [*a, *b]) >= 377:
            eligible.append(k)
    if not eligible:
        raise ValueError("No gain with valid controls")

    def rank(k):
        rows = scores[PAIRS[k][0]]
        return (*(min(row[i] for row in rows) for i in (3, 2, 1)), -k)

    return max(eligible, key=rank)


def inputs():
    for k, pair in PAIRS.items():
        z = gain.d.trial.stage() if k == 1 else gain.stage()
        for name in pair:
            yield name, z


def choice_config():
    return {
        "driver": checksum(SCRIPT),
        "scorer": checksum(Path(scoring.__file__)),
        "gains": read(gain.READY)["digest"],
        "gates": read(g.READY)["digest"],
        "trials": {k: read(z.marker(t.DIRECT, k))["digest"] for k, z in inputs()},
        "restored": [
            read(z.marker(t.DIRECT, z.w.RESET))["digest"]
            for z in (gain.d.trial.stage(), gain.stage())
        ],
        "teacher": [
            read(draw.study().teacher().marker(t.s.TEST))["digest"]
            for draw in g.w.r.DRAWS.values()
        ],
    }


def checked(file=CHOICE):
    result = j.c.load(file, choice_config())
    if (
        set(result["scores"]) != {k for v in PAIRS.values() for k in v}
        or select(result["scores"]) != result["scale"]
    ):
        raise ValueError("Selection changed")
    return result


def choose():
    if CHOICE.is_file():
        return checked()
    ROOT.mkdir(exist_ok=True, parents=True)
    cfg = choice_config()
    for z in (gain.d.trial.stage(), gain.stage()):
        z.checked(t.DIRECT, z.w.RESET)
    seen = {}
    for label, draw in g.w.r.DRAWS.items():
        qs = g.s.opening.draw(label)
        ref = draw.study().teacher().checked(t.s.TEST)
        seen[label] = qs, scoring.score(qs, ref["rows"], t.KINDS)[1]
    stats = {}
    for name, z in inputs():
        data = z.checked(t.DIRECT, name)
        values = []
        for label, (qs, target) in seen.items():
            counts, scores = scoring.score(qs, data[label]["rows"], t.KINDS)
            values.append(
                [
                    counts[1],
                    *(
                        len(scores[k] & target[k])
                        for k in ("answer", "reversal", "both")
                    ),
                ]
            )
        stats[name] = values
    selection = {"scores": stats, "scale": select(stats)}
    j.c.save(CHOICE, cfg, selection, checked)
    print("Frozen Reader strength", selection["scale"], flush=True)


@cache
def locked():
    return checked()["scale"]


def deployment(key):
    if key == t.REF:
        return t.deployment(t.REF)
    if key == MIDDLE:
        return lookup.fit.deployment(lookup.tr.WIDE, lookup.fit.BASE)
    if key in (c.BASE, c.RESET):
        return g.deployment(g.ORIGINAL)
    if key in (PRIMARY, REVERSE):
        return g.deployment(g.BOTH if key == PRIMARY else g.BACK)
    if key == MID:
        return gain.deployment(MID)
    if key not in (SELECTED, INVERSE):
        raise ValueError("Unknown gate file")
    scale = locked()
    file = PAIRS[scale][int(key == INVERSE)]
    return (g if scale == 1 else gain).deployment(file)


def generate(seed):
    return {
        t.s.TEST: [
            q._replace(uid="delivery-" + q.uid, group="delivery-" + q.group)
            for q in t.generate(seed)[t.s.TEST]
        ]
    }


def spec():
    return {
        **t.spec(),
        "driver_delivery": checksum(SCRIPT),
        "generator": checksum(t.SCRIPT),
        "choice": read(CHOICE)["digest"],
        "prior": read(previous.SEAL)["digest"],
        "deployments": {k: deployment(k)[1] for k in ARMS},
    }


@cache
def study():
    z = j.d.previous.isolate(t)
    z.ROOT, z.SEAL, z.SCRIPT = ROOT, SEAL, SCRIPT
    z.ARMS = ARMS
    z.spec, z.generate, z.deployment = spec, generate, deployment
    return z


@cache
def questions():
    panel = previous.unique(study().panel().study()[t.s.TEST])
    old = {q.prompt for q in previous.questions()}
    if any(q.prompt in old for q in panel):
        raise ValueError("Repeated review question")
    return panel


def seal():
    for key in ARMS[:-1]:
        _, ref, paths = deployment(key)
        g.tr.r.t.a.verify(ref, paths)
    study().panel().freeze()
    questions()


def jobs():
    from campaign import Work

    args = (*j.c.d.job().command[:-2], SCRIPT.name)
    cpu = ("python3", "-B", SCRIPT.name)
    deps = [
        previous.SEAL,
        *(z.marker(t.DIRECT, z.w.RESET) for z in (gain.d.trial.stage(), gain.stage())),
    ]
    yield Work("gate-confirm-select", CHOICE, (*cpu, "choose"), tuple(deps))
    deps.append(CHOICE)
    yield Work("gate-confirm-seal", SEAL, (*cpu, "seal"), tuple(deps))
    deps.append(SEAL)
    student = study().student()
    for key in ARMS:
        marker = student.marker(key, t.DIRECT)
        yield Work(
            "gate-confirm-direct-" + key, marker, (*args, t.DIRECT, key), tuple(deps)
        )
        deps.append(marker)
    teacher = study().teacher().marker(t.s.TEST)
    yield Work(
        "gate-confirm-teacher",
        teacher,
        ("./vllm-run", "memory_watch.py", SCRIPT.name, t.TEACHER),
        tuple(deps),
    )
    deps.append(teacher)
    for key in ARMS:
        marker = student.marker(key, t.LONG)
        yield Work(
            "gate-confirm-reserve-" + key, marker, (*args, t.LONG, key), tuple(deps)
        )
        deps.append(marker)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        mode = sys.argv[1]
        if mode == "choose":
            choose()
        elif mode == "seal":
            seal()
        else:
            questions()
            if mode == t.TEACHER:
                study().teacher().run()
            elif mode in (t.DIRECT, t.LONG):
                study().student().run(sys.argv[2], mode)
            else:
                raise ValueError("Unexpected exposure")
