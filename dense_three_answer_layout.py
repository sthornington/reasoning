"""Correct the label to operation map and test a three-row edit on free tool sessions."""

import math
import struct
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import dense_three_answer_steps as prior
import dense_three_span_fit as span
from binding_portable import checksum
from dense_action_parent import isolated
from skills_probe import digest
from width_study import read

SCRIPT = Path(__file__)
old, trial = prior.fit, prior.trial
ROOT = old.ROOT / "layout"
BASE, FLAG, MERGE, BOTH, RESET = ORDER = (
    "legacy",
    "mode3",
    "merged",
    "names",
    "rollback",
)
EDITS = ORDER[1:-1]
WEIGHTS = struct.Struct("<8448f")
NAMES = (14, 18)
SPACE = 6


def mapping():
    terms = [r for r in old.capture.tr.commands.manifest()[0] if r[3]]
    counts = Counter()
    for r in terms:
        a = old.source.slot(*r[2:5])
        b = span.slot(*r[2:5])
        if a != b:
            if a not in NAMES or b != SPACE or r[5] != 1032:
                raise ValueError("Unexpected operation change")
            counts[a, r[0] < 12] += 1
    if counts != {(14, True): 48, (18, True): 48, (14, False): 24, (18, False): 24}:
        raise ValueError("Unreproduced separator mismatch")
    return digest(terms)


def program(kind):
    src = prior.program(kind)
    found = "bridge.slot=step==0 ? 2 : step+13;"
    if src.count(found) != 1:
        raise ValueError("Changed answer schedule")
    return src.replace(
        found, "bridge.slot=step==0 ? 2 : ((step==1 || step==5) ? 6 : step+13);"
    )


correct = isolated(prior)
correct.SCRIPT, correct.ROOT = SCRIPT, ROOT / "assisted"
correct.backend.SCRIPT, correct.backend.ROOT, correct.backend.program = (
    SCRIPT,
    correct.ROOT,
    program,
)
correct.backend.native.cache_clear()
correct.native = correct.backend.native(correct.runner.TOOLS)
correct.cases = prior.cases


def marker(c):
    if c not in old.cap.CUTS:
        raise ValueError("Unknown model")
    return ROOT / (c + ".json")


def head(c, arm):
    if arm not in ORDER:
        raise ValueError("Unknown command correction")
    if arm in (BASE, RESET):
        return old.head(c, old.BOTH)
    return ROOT / (c + "-" + arm + ".head")


def span_row(i):
    return slice(old.OFFSET + i * old.WIDTH, old.OFFSET + (i + 1) * old.WIDTH)


def install(source, original):
    header, offset, stride = old.earlier.boundaries(source[: old.LENGTH])
    if (
        len(source) != len(original)
        or len(source) != old.LENGTH + 8 + 9 * 4 * old.source.W
        or offset != old.OFFSET
        or stride != old.WIDTH
        or stride != WEIGHTS.size
        or struct.unpack_from("<i", source, header) != (4,)
        or source[:offset] != original[:offset]
        or source[old.LENGTH :] != original[old.LENGTH :]
    ):
        raise ValueError("Incompatible command head")
    # The older decoder still reads 14 and 18 as spaces. It has no multi-token names.
    legacy = bytearray(source)
    struct.pack_into("<i", legacy, header, 3)
    merged = bytearray(source)
    # A shared design and ridge coefficient make the solve linear in the target.
    vectors = [WEIGHTS.unpack(source[span_row(i)]) for i in (SPACE, *NAMES)]
    w = [math.fsum(v) for v in zip(*vectors, strict=True)]
    if not all(map(math.isfinite, w)):
        raise ValueError("Invalid space row")
    merged[span_row(SPACE)] = WEIGHTS.pack(*w)
    names = bytearray(merged)
    for i in NAMES:
        merged[span_row(i)] = bytes(stride)
        names[span_row(i)] = original[span_row(i)]
    return {FLAG: bytes(legacy), MERGE: bytes(merged), BOTH: bytes(names)}


def config(c):
    old.checked(c)
    return {
        "source": checksum(SCRIPT),
        "span": checksum(span.SCRIPT),
        "mapping": mapping(),
        "parent": read(old.marker(c))["digest"],
        "joint": checksum(head(c, BASE)),
        "original": checksum(old.head(c, old.BASE)),
        "previous": checksum(trial.SCRIPT),
    }


def changes(c):
    return install(head(c, BASE).read_bytes(), old.head(c, old.BASE).read_bytes())


def checked(c, file=None):
    doc = old.STORE.load(file or marker(c), config(c))
    if (
        set(doc) != set(EDITS)
        or len(set(doc.values()) | {checksum(head(c, BASE))}) != 4
    ):
        raise ValueError("Missing decoder comparison")
    for arm, expected in changes(c).items():
        if head(c, arm).read_bytes() != expected or doc[arm] != checksum(head(c, arm)):
            raise ValueError("Unexpected change outside the three rows")
    return doc


def fit(c):
    cfg = config(c)
    files = {}
    ROOT.mkdir(exist_ok=True, parents=True)
    for arm, raw in changes(c).items():
        head(c, arm).write_bytes(raw)
        files[arm] = checksum(head(c, arm))
    old.STORE.save(marker(c), cfg, files, lambda f: checked(c, f))
    print("Verified decoder choices and three-row corrections", c, flush=True)


model = SimpleNamespace(
    cap=old.cap,
    head=head,
    marker=marker,
    ORDER=ORDER,
    BASE=BASE,
    RESET=RESET,
    BOTH=BOTH,
    EDITS=EDITS,
    checked=checked,
    old=SimpleNamespace(ROUTE=old.BOTH),
)
sessions = isolated(trial)
sessions.fit, sessions.parent = model, trial.engine
(
    sessions.engine.SCRIPT,
    sessions.engine.ROOT,
    sessions.engine.fit,
    sessions.engine.ORDER,
) = (SCRIPT, ROOT / "evidence", model, ORDER)
sessions.test.SCRIPT, sessions.test.ROOT, sessions.test.fit = (
    SCRIPT,
    ROOT / "controls",
    model,
)
sessions.COMPARE = (BASE, BOTH, RESET)


def verify_logic(c, p):
    checked(c)
    z = sessions.test.stage(c, p)
    before = z.checked(p, BASE)[:2]
    if (
        before != trial.test.stage(c, p).checked(p, old.BOTH)[:2]
        or before != z.checked(p, RESET)[:2]
        or before[1] != z.checked(p, BOTH)[1]
    ):
        raise ValueError("The earlier decisions or comparison changed")


sessions.verify_logic = verify_logic


def build_job():
    from campaign import Work

    return Work(
        "layout-build",
        correct.native.BUILD,
        ("flock", ".local/budget-export.lock", "python3", "-B", SCRIPT.name, "build"),
        (prior.native.BUILD,),
    )


def jobs(c):
    from campaign import Work

    driver = old.cap.twin.job(old.cap.twin.CUTS[0]).command[:-2]
    yield Work(
        "layout-fit-" + c,
        marker(c),
        ("python3", "-B", SCRIPT.name, c, "fit"),
        (old.marker(c),),
    )
    yield Work(
        "layout-steps-" + c,
        correct.marker(c),
        (*driver, SCRIPT.name, c, "steps"),
        (prior.marker(c), correct.native.BUILD, marker(c)),
    )
    deps = [marker(c), trial.engine.marker(c), correct.marker(c)]
    for arm in ORDER:
        path = sessions.engine.stage(c).marker(arm)
        yield Work(
            "layout-session-" + c + "-" + arm,
            path,
            (*driver, SCRIPT.name, c, arm),
            tuple(deps),
        )
        deps.append(path)
    for p in (trial.REPLAY, *trial.logic.prior.PANELS):
        path = sessions.test.marker(c, p)
        yield Work(
            "layout-guard-" + c + "-" + p,
            path,
            (*driver, SCRIPT.name, c, p),
            (*deps, trial.test.marker(c, p)),
        )
        deps.append(path)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "build":
            correct.native.build()
            correct.native.built()
            print("Compiled the shared space intervention")
        else:
            c, job = sys.argv[1:]
            if job == "fit":
                fit(c)
            elif job == "steps":
                checked(c)
                correct.run(c)
            elif job in trial.logic.PANELS:
                sessions.SCRIPT = SCRIPT
                sessions.independent(c, job)
            else:
                sessions.run(c, job)
