"""Return the strongest block and spend exactly the same number of bytes elsewhere."""

import math
import sys
from functools import cache
from pathlib import Path

import dense_three_reinstate_repeat as screen
import dense_three_reinstate_report as calibration
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
s = screen.first
ROOT = s.ROOT / "repayment"
READY = ROOT / "layout.json"
PLAIN, CONTROL, FOCUS, RESET = ORDER = (s.SMALL, "matched", "protected", s.RESET)
PANELS = screen.data.PANELS


def effects(scores):
    wide, narrow = [scores[a][3] for a in (s.BASE, s.SMALL)]
    out = []
    for i in s.BLOCKS:
        u, v, x, y = [scores[m + str(i)][3] for m in s.METHODS]
        loss, back, _ = calibration.recovery(wide, narrow, u, v)
        other_loss, other_back, _ = calibration.recovery(wide, narrow, x, y)
        out.append([i, loss - other_loss, back - other_back])
    return out


def choose(rows):
    if [i for i, _, _ in rows] != list(s.BLOCKS) or any(
        not isinstance(x, int) or abs(x) > 96 for _, a, b in rows for x in (a, b)
    ):
        raise ValueError("Missing paired effects")
    return max(rows, key=lambda v: (min(v[1:]), sum(v[1:]), -v[0]))[0]


def objective(train, groups):
    """Use the same normalized blend of final, contrast, command and earlier states."""
    matrix = []
    for views, ids in zip(train, groups, strict=True):
        terms = []
        if len(views) != 7:
            raise ValueError("Missing response matrices")
        for r, x in enumerate(views):
            energy = sum(x[j][k] for j in ids for k in ids)
            if not 0 < energy < math.inf:
                raise ValueError("Empty surviving response")
            terms.append((x, 0.5 / (3 if r < 3 else 4) / energy))
        matrix.append(
            {j: {k: sum(x[j][k] * v for x, v in terms) for k in ids} for j in ids}
        )
    return matrix


def settle(protected, original, narrow, grams):
    """Pay for each returned group with the least costly extra deletion."""
    if narrow[: len(original)] != original:
        raise ValueError("Different baseline")
    extra = narrow[len(original) :]
    target, control = s.groups(extra, protected)
    if not target:
        raise ValueError("Empty intervention")
    kept = s.pack.layout(original)
    cost = objective(grams, kept)
    current = [{k for j, k in extra if j == i} for i in range(len(kept))]
    payment = []
    for _ in target:
        choices = []
        for i, ids in enumerate(kept):
            if i in (0, protected) or (i in s.ADAPTED) != (protected in s.ADAPTED):
                continue
            if 2 * (len(ids) - len(current[i]) - 1) < s.pack.rank.SIZES[i]:
                continue
            for j in ids:
                if j not in current[i]:
                    e = cost[i][j]
                    delta = e[j] + 2 * sum(e[k] for k in sorted(current[i]))
                    choices.append((delta, i, j))
        if not choices:
            raise ValueError("No equal-cost replacement")
        _, i, j = min(choices)
        current[i].add(j)
        payment.append([i, j])
    plans = {PLAIN: narrow}
    for key, restored in ((FOCUS, target), (CONTROL, control)):
        ids = [v for v in narrow if v not in restored] + payment
        s.pack.layout(ids)
        if (
            len(ids) != len(narrow)
            or ids[: len(original)] != original
            or (
                sum(i in s.ADAPTED for i, k in ids)
                != sum(i in s.ADAPTED for i, k in narrow)
            )
        ):
            raise ValueError("Unmatched byte cost")
        plans[key] = ids
    return plans, payment


def plans(block):
    prior = s.manifest()
    return settle(
        block, prior[s.BASE], prior[s.SMALL], s.fit.plan.stats.checked()["train"]
    )


def spec():
    return {
        "script": checksum(SCRIPT),
        "readout": checksum(Path(calibration.__file__)),
        "screen": checksum(screen.SCRIPT),
        "controls": read(s.READY)["digest"],
        "result": read(screen.study.DONE)["digest"],
        "writer": checksum(s.pack.SCRIPT),
        "grams": read(s.fit.plan.stats.READY)["digest"],
        "head": checksum(s.export.head(s.BASE)),
    }


def checked(file=READY):
    doc = s.export.local.STORE.load(file, spec())
    k = choose(doc["effects"])
    proposed, payment = plans(k)
    files = doc["files"]
    if (
        k != doc["block"]
        or payment != doc["payment"]
        or proposed != doc["masks"]
        or set(files) != set(ORDER[:-1])
        or files[PLAIN] != s.checked()[PLAIN]
        or len({v["model"] for v in files.values()}) != 3
        or len({(v["bytes"], v["parameters"]) for v in files.values()}) != 1
    ):
        raise ValueError("Unmatched equal-size repair")
    for a, ids in proposed.items():
        s.fit.fit.validate(files[a], s.fit.fit.parent.config()["parent"], ids)
    return doc


def build():
    if READY.exists():
        return checked()
    initial = spec()
    screen.verify()
    scores, _, _ = calibration.gather(screen.study, screen.questions())
    rows = effects(scores)
    block = choose(rows)
    variants, payment = plans(block)
    files = {a: s.pack.build(ids) for a, ids in variants.items()}
    if spec() != initial:
        raise ValueError("Changed measurements")
    ROOT.mkdir(parents=True, exist_ok=True)
    s.export.local.STORE.save(
        READY,
        initial,
        {
            "masks": variants,
            "payment": payment,
            "block": block,
            "effects": rows,
            "files": files,
        },
        checked,
    )
    print(
        "Matched physical replacements",
        block,
        len(payment),
        files[PLAIN]["bytes"],
        flush=True,
    )


@cache
def indices(p):
    qs = screen.data.questions()[screen.data.section(p)]
    ids = tuple(i for i, q in enumerate(qs) if int(q.group.split("-")[-1]) >= 4)
    if len(ids) != 768 or set(ids) & set(screen.selection()):
        raise ValueError("Invalid split")
    return ids


@cache
def inputs(p):
    all_inputs = s.trial.words.inputs(p)
    return [all_inputs[i] for i in indices(p)]


@cache
def stage(p):
    if p not in PANELS:
        raise ValueError("Unknown panel")
    z = isolated(s.trial.words.models.parent.base).stage()
    z.ROOT, z.ARMS, z.CROSS = ROOT, {p: ORDER}, p
    z.runner = s.trial.runner.native(s.trial.runner.LOGIC)
    z.gain.BASE, z.gain.RESET = PLAIN, RESET
    z.fit.head = z.gain.head = lambda a: s.export.head(s.BASE)
    z.requests = inputs
    files = checked()["files"]

    def config(panel, a):
        if p != panel or a not in ORDER:
            raise ValueError("Unknown comparison")
        return {
            "script": checksum(SCRIPT),
            "decoder": checksum(Path(z.__file__)),
            "native": z.runner.built(),
            "head": checksum(z.fit.head(a)),
            "manifest": read(READY)["digest"],
            "arm": a,
            "panel": panel,
            "source": read(screen.data.READY)["digest"],
            "original": {"model": files[PLAIN if a == RESET else a]},
            "requests": digest(inputs(p)),
        }

    z.config = config
    return z


def marker(p):
    return ROOT / p / (RESET + ".json")


def verify(p):
    z = stage(p)
    original = z.checked(p, PLAIN)[:2]
    if original != z.checked(p, RESET)[:2]:
        raise ValueError("Failed physical rollback")
    if s.trial.marker(p, s.trial.RESET).exists():
        earlier = s.trial.study().stage(p).checked(p, PLAIN)
        if any(
            original[k][j] != earlier[k][i]
            for k in (0, 1)
            for j, i in enumerate(indices(p))
        ):
            raise ValueError("Changed unscaled replies")
    for a in ORDER:
        z.checked(p, a)


def run(p):
    doc = checked()
    z = stage(p)
    for a in ORDER:
        name = PLAIN if a == RESET else a
        if not z.marker(p, a).exists():
            with s.export.folder() as paths:
                ref = s.pack.build(doc["masks"][name], paths)
                if ref != doc["files"][name]:
                    raise ValueError("Unreproducible packed weights")
                z.fit.deployment = lambda key, paths=paths, ref=ref: (
                    11,
                    ref,
                    paths,
                    key,
                )
                z.run(p, a)
        z.checked(p, a)
    verify(p)
    if checked() != doc:
        raise ValueError("Changed plans")
    print("Verified equal-size recovery and rollback", p, flush=True)


def jobs():
    from campaign import Work

    yield Work(
        "repay-export",
        READY,
        ("flock", ".local/absorb.lock", "python3", "-B", SCRIPT.name, "build"),
        (
            screen.study.DONE,
            s.trial.marker(screen.SOURCE, s.trial.RESET),
            s.fit.plan.stats.READY,
        ),
    )
    deps = [
        READY,
        screen.data.READY,
        screen.data.DEST,
        s.trial.runner.native(s.trial.runner.LOGIC).BUILD,
    ]
    for p in PANELS:
        yield Work(
            "repay-" + p,
            marker(p),
            (*screen.job().command[:-1], SCRIPT.name, p),
            tuple(deps),
        )
        deps.append(marker(p))


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1:] == ["build"]:
            build()
        else:
            run(sys.argv[1])
