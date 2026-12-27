"""Fresh free answers on held-out arithmetic pairs and independent retention checks."""

import argparse

from conditional_swap import ARMS as MIXES
from conditional_swap import SCAN, model
from conditional_width import models as conditional_models
from host_snapshot import fingerprint
from inquiry import write
from redistribute import EXTRA, GROUPS, LARGER, layout
from redistribute import name as profile
from route_transfer import load_checked
from skills_probe import LAB
from subtraction import EVAL, ROOT, names, narrow
from teach_large import LargeTeacher
from width_eval import evaluate_exact, screen
from width_study import ROOT as WIDTH
from width_study import SEEDS, read


def run(name):
    folder = ROOT / name
    folder.mkdir(exist_ok=True, parents=True)
    if name == "teacher":
        engine = LargeTeacher(memory_fraction=0.695)
        from infer import path_for

        identity = path_for("teacher").name
    else:
        engine, identity = load_checked(name)
        if name.startswith("mix_"):
            _, raw_seed, arm = name.split("_")
            if read(SCAN / raw_seed / "complete.json")["outputs"][arm] != identity:
                raise ValueError("Unexpected weight transfer")
        if name.startswith("protect_"):
            _, raw_seed, arm = name.split("_")
            seed = int(raw_seed)
            expected = layout(seed, arm)
            if engine.model.config.ffn_widths != expected:
                raise ValueError("Protected layout changed")
            base = read(LAB / narrow(seed) / "export.json")
            extra = 3 * engine.model.config.hidden_size * EXTRA if arm in LARGER else 0
            if (
                read(LAB / name / "export.json")["parameters"]
                != base["parameters"] + extra
            ):
                raise ValueError("Protection changed the parameter budget")
        if name.startswith("sum_"):
            recipe = read(LAB / name / "edit.json")
            if (
                recipe["narrow"]
                != read(LAB / narrow(recipe["seed"]) / "export.json")["digest"]
            ):
                raise ValueError("Wrong source")
            if (
                read(LAB / name / "export.json")["parameters"]
                != read(LAB / narrow(recipe["seed"]) / "export.json")["parameters"]
            ):
                raise ValueError("Repair grew the model")
    from subtraction import tasks

    for split in EVAL:
        evaluate_exact(engine, tasks(split), folder / (split + ".json"))
    if name != "teacher":
        if fingerprint(engine.model) != identity:
            raise ValueError("Checkpoint changed")
        if not (WIDTH / name / "screen.json").is_file():
            screen(name, (engine, identity))
        if read(WIDTH / name / "screen.json")["digest"] != identity:
            raise ValueError("Guard result changed")
    write(folder / "complete.json", {"identity": identity, "budget": 12})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "name",
        choices=[
            "teacher",
            *(name for seed in SEEDS for name in names(seed)),
            *(name for seed in SEEDS for name in conditional_models(seed)),
            *(model(seed, arm) for seed in SEEDS for arm in MIXES),
            *(profile(seed, arm) for seed in SEEDS for arm in GROUPS + LARGER),
        ],
    )
    run(p.parse_args().name)
