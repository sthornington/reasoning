"""Switch only the instruction for how to submit a voltage and card number."""

import sys
from functools import lru_cache
from pathlib import Path

import dense_battery_trial as base
from binding_portable import checksum
from skills_probe import digest
from width_study import read

ROOT = base.ROOT / "instruction"
READY = ROOT / "inputs.json"
SCRIPT = "dense_battery_cue.py"
t, n, fit, TEACHER = base.t, base.n, base.fit, base.TEACHER
SYSTEM = (
    base.SYSTEM.splitlines()[0]
    + "\nSubmit a single action without explanation. Give YES or NO followed by the test card number and the voltage for the test month, separated by spaces. Omit units."
)


def cases():
    for q in base.cases():
        if (
            q["system"] == SYSTEM
            or q["system"].splitlines()[0] != SYSTEM.splitlines()[0]
        ):
            raise ValueError("Changed description")
        yield {**q, "system": SYSTEM}


def cfg():
    return {
        "study": checksum(Path(__file__)),
        "prior": base.cfg(),
        "inputs": read(base.READY)["digest"],
        "data": digest(list(cases())),
    }


def checked(path=READY):
    data = base.panel().validate(n.c.load(path, cfg()))
    previous = base.checked()
    if set(map(tuple, data)) & {tuple(p) for p, _ in previous}:
        raise ValueError("Unchanged instructions")
    return [(p, y) for p, (_, y) in zip(data, previous, strict=True)]


def prepare():
    if READY.is_file():
        return checked()
    tok = base.source.training.tokenizer()
    encode = base.source.training.encode
    if encode(tok, base.cases()) != [p for p, _ in base.checked()]:
        raise ValueError("Original input changed")
    ROOT.mkdir(exist_ok=True, parents=True)
    n.c.save(READY, cfg(), encode(tok, cases()), checked)
    print("Verified changed submission instructions", base.N)


assess = base.assess


@lru_cache(maxsize=1)
def stage():
    study = fit.cap.parent.isolated(base.run.check.source)
    study.cases = sys.modules[__name__]
    study.SCRIPT = SCRIPT
    study.ORIGINAL = base.JOINT
    study.base = base.stage().base
    study.f = fit
    study.RULES = (base.JOINT, fit.DIRECT, fit.DONOR, fit.RESET)
    study.ARMS = {k: v for k, v in base.stage().ARMS.items() if v[1] in study.RULES}
    study.runner = base.run.stage
    return study


def jobs():
    from campaign import Work

    for w in stage().jobs():
        if w.marker == READY:
            yield Work(
                "battery-cue-inputs",
                READY,
                ("./torch-run", SCRIPT, "inputs"),
                (base.READY,),
            )
        else:
            name = w.command[-1]
            yield Work(
                "battery-cue-" + name,
                w.marker,
                w.command,
                (*w.requires, base.stage().marker(name)),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if sys.argv[1] == "inputs":
            prepare()
        else:
            stage().experiment().run(sys.argv[1])
