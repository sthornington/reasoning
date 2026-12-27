"""Independent generation without head interventions or donor activations."""

import argparse

from binding import ROOT, TESTS, models, protocol, questions, summarize
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from operands import BUDGET
from route_transfer import load_checked
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def metadata(identity):
    return {
        "model": identity,
        "protocol": [protocol(tag) for tag in TESTS],
        "limit": BUDGET,
    }


def assess(name, engine, identity):
    from width_eval import evaluate_exact, screen

    folder = ROOT / name
    meta = metadata(identity)
    previous = folder / "model.json"
    if previous.exists() and read(previous) != meta:
        raise ValueError("Mismatched binding inputs")
    write(previous, meta)
    for tag in TESTS:
        path = folder / f"{tag}.json"
        evaluate_exact(engine, questions(tag), path)
        hits, changes = summarize(tag, read(path))
        print(
            name,
            tag,
            {k: sum(v.values()) for k, v in hits.items()},
            changes,
            flush=True,
        )
    if name.startswith("bind_"):
        from operand_order import examples
        from subtraction import EVAL, tasks

        if not (WIDTH / name / "screen.json").exists():
            screen(name, (engine, identity))
        if read(WIDTH / name / "screen.json")["digest"] != identity:
            raise RuntimeError("Prior skill checks changed")
        for tag in EVAL:
            evaluate_exact(engine, tasks(tag), folder / f"hike-{tag}.json")
        evaluate_exact(engine, examples(), folder / "order.json")
    if name != "teacher" and fingerprint(engine.model) != identity:
        raise RuntimeError("Evaluation changed parameters")
    write(folder / "complete.json", meta)


def teacher(engine):
    if engine.thinking:
        raise ValueError("Expected direct teacher")
    if not (ROOT / "teacher/complete.json").exists():
        assess("teacher", engine, path_for("teacher").name)


def run(name):
    if name == "teacher":
        from teach_large import LargeTeacher

        return teacher(LargeTeacher(memory_fraction=0.695))
    engine, identity = load_checked(name)
    if name.startswith("bind_"):
        from binding_edit import verify

        verify(name, engine, identity)
    assess(name, engine, identity)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=["teacher", *(name for seed in SEEDS for name, _ in models(seed))],
    )
    run(p.parse_args().name)
