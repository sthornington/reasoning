"""Test frozen layer 18 edits on an existing independent set of teacher generations."""

from contextlib import nullcontext
from functools import cache
from pathlib import Path

import dense_reasoning_write as e
from binding_portable import checksum
from dense_action_parent import isolated
from width_study import read

SCRIPT = Path(__file__)
b, r, MODE = e.b, e.r, e.MODE
ROOT = e.ROOT / "independent"
DONE = ROOT / "verified.json"
BASE = "original"
ARMS = (BASE, e.MATCH, e.CONTROL, e.REVERSE, e.SCRAMBLE)
cohort = b.test.a.fresh


@cache
def config():
    e.checked()
    panel = cohort()
    sources = {key for s in r.PANELS for key in r.p.all_requests(r.reference(s)[0])}
    tested = {key for s in b.FORMS for key in b.test.cohort().requests(s)}
    other = {key for s in b.FORMS for key in panel.requests(s)}
    if len(other) != 1152 or other & (sources | tested):
        raise ValueError("Previously used requests")
    for s in b.FORMS:
        panel.reference(s).checked(b.LONG)
    return {
        "driver": checksum(SCRIPT),
        "frozen": read(e.DONE)["digest"],
        "columns": {a: checksum(e.location(a)) for a in e.ARMS},
        "panel": panel.validate(),
        "teacher": [read(panel.reference(s).marker(b.LONG))["digest"] for s in b.FORMS],
        "arms": list(ARMS),
    }


@cache
def stage(arm, form):
    if arm not in ARMS or form not in b.FORMS:
        raise ValueError("Unknown replication")
    unit = isolated(b.ref)
    unit.ROOT = ROOT / arm / form
    unit.panel = cohort().reference(form).panel
    unit.config = lambda mode: {**config(), "arm": arm, "form": form, "mode": mode}
    return unit


def records():
    result = {}
    for a in ARMS:
        result[a] = []
        for s in b.FORMS:
            unit = stage(a, s)
            unit.checked(MODE)
            result[a].append(read(unit.marker(MODE))["digest"])
    return result


def checked(file=None):
    data = b.ref.STORE.load(file or DONE, config())
    if data != records():
        raise ValueError("Changed responses")
    return data


def run():
    import torch

    from rule_cross import signature

    if DONE.exists():
        return checked()
    torch.set_num_threads(3)
    cfg = config()
    previous = e.checked()
    if signature(b.SMALL) != b.SOURCES[b.SMALL]:
        raise ValueError("Changed source")
    engine = b.infer.Student(direct=True)
    engine.model.requires_grad_(False)
    wrapper = b.Engine(engine)
    idx = e.orders()
    weight = e.projection(engine).weight
    original = {k: r.checked()[k]["base"] for k in (r.VERIFY, r.REPEAT)}
    for arm in ARMS:
        if arm == BASE:
            context = nullcontext()
        else:
            w = (
                torch.frombuffer(
                    bytearray(e.location(arm).read_bytes()), dtype=torch.bfloat16
                )
                .view(3072, r.ACTIVE)
                .cuda()
            )
            context = e.apply(weight, idx[arm], w)
        with context as norm:
            target = original if arm == BASE else previous[arm]
            if norm != target.get("norm") or e.margins(engine) != {
                k: target[k] for k in original
            }:
                raise ValueError("Failed to reproduce frozen intervention")
            for s in b.FORMS:
                unit = stage(arm, s)
                unit.ROOT.mkdir(parents=True, exist_ok=True)
                unit.run(MODE, wrapper)
                unit.checked(MODE)
        if e.margins(engine) != original:
            raise ValueError("Failed rollback")
        print("Verified independent trial and rollback", arm, flush=True)
    prompts = b.q.first(cohort().panel(b.FORMS[0]))[: b.ref.BATCH]
    if (
        wrapper.generate(prompts, b.ref.limit(MODE))
        != stage(BASE, b.FORMS[0]).checked(MODE)[1][: len(prompts)]
    ):
        raise ValueError("Changed opening after rollback")
    b.ref.STORE.save(DONE, cfg, records(), checked)
    return checked()


def job():
    from campaign import Work

    return Work(
        "reasoning-single-transfer",
        DONE,
        ("./torch-run", SCRIPT.name),
        (e.DONE, *(cohort().reference(s).marker(b.LONG) for s in b.FORMS)),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run()
