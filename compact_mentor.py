"""Distill the same large teacher into both already compressed students."""

from compact_transfer import DISTILL, VOCABULARY, model, verify
from condition_edit import fit, recipe, supervision
from condition_map import measure, prepare
from condition_study import protocol
from core_fit import layers_of
from dispatch_probe import by_layer
from distill_answers import store
from host_snapshot import fingerprint
from infer import path_for
from inquiry import write
from route_transfer import load_checked
from skills_probe import LAB, digest
from width_study import read


def training_spec(seed, arm):
    base, mode = DISTILL[arm]
    if mode == "randomheads":
        mode = "random"
    student = model(seed, base)
    original = recipe(seed, mode)
    labels = supervision()[mode]
    if original["targets"] != digest(labels):
        raise ValueError("Wrong teacher labels")
    return {
        **original,
        "student": student,
        "mapped_on": original["source"],
        "source": verify(student),
        "teacher": path_for("teacher").name,
        "fit": protocol("fit"),
        "replicate": protocol("replicate"),
        "used": sum(x >= 0 for x in labels),
        **({"normalization": "vocabulary"} if arm in VOCABULARY else {}),
    }


def check_export(name, training, export):
    baseline = read(LAB / training["student"] / "export.json")
    validation = read(LAB / name / "validation.json")
    if (
        baseline["digest"] != training["source"]
        or export["digest"] == training["source"]
        or validation["model"] != export["digest"]
        or validation["trainable"] <= 0
        or any(export[k] != baseline[k] for k in ("parameters", "bytes"))
        or read(LAB / name / "width.json")
        != read(LAB / training["student"] / "width.json")
    ):
        raise ValueError("Changed size, ineffective edit or wrong source")


def replicated(engine):
    import torch

    with torch.no_grad():
        return measure(engine, prepare(engine.tok, "replicate")).tolist()


def train(seed, arm, info):
    name = model(seed, arm)
    training = info["training"]
    student = training["student"]
    engine, fp = load_checked(student)
    if fp != training["source"]:
        raise ValueError("Wrong student before transfer")
    engine.model.requires_grad_(False)
    blocks = layers_of(engine)
    modules = {i: blocks[i].self_attn.o_proj for i in by_layer(training["sites"])}
    original = {i: m.weight for i, m in modules.items()}
    tmp = LAB / (name + ".partial")
    tmp.mkdir(exist_ok=True)
    handles = []
    before = replicated(engine)
    try:
        count = fit(engine, training, modules, handles)
        after = replicated(engine)
        store(engine, tmp)
        export = read(tmp / "export.json")
        write(tmp / "width.json", read(LAB / student / "width.json"))
        write(
            tmp / "validation.json",
            {
                "model": export["digest"],
                "before": before,
                "after": after,
                "trainable": count,
            },
        )
        check_export(tmp.name, training, export)
    finally:
        for h in handles:
            h.remove()
        for i, w in original.items():
            modules[i].weight = w
        if fingerprint(engine.model) != fp or replicated(engine) != before:
            raise RuntimeError("Source rollback failed")
    write(tmp / "compact.json", info)
    tmp.rename(LAB / name)


def replay(engine, name, identity):
    v = read(LAB / name / "validation.json")
    if v["model"] != identity or v["after"] != replicated(engine):
        raise RuntimeError("Exported student did not reproduce the merged edit")


def long_jobs(seed):
    from campaign import Work
    from condition_study import ROOT, file

    for arm in ("joint", "mentor", "thin", "thinmentor"):
        name = model(seed, arm)
        yield Work(
            "compact-long-" + name,
            ROOT / name / "long.json",
            ("./torch-run", "compact_mentor.py", name),
            (file(name, "test", "direct"), file("teacher", "test", "deliberating")),
        )


def long_test(name):
    from condition_study import ROOT, evaluate
    from extended_study import configure

    engine, identity = load_checked(name)
    if verify(name) != identity:
        raise ValueError("Student mismatch")
    configure(engine)
    evaluate(engine, name, identity, "test", "deliberating")
    if fingerprint(engine.model) != identity:
        raise RuntimeError("Changed student during deliberation")
    write(ROOT / name / "long.json", {"model": identity, "test": protocol("test")})


if __name__ == "__main__":
    import argparse

    from width_study import SEEDS

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=[j.command[-1] for s in SEEDS for j in long_jobs(s)])
    long_test(p.parse_args().name)
