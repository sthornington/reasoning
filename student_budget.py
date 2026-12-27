"""Repeat the extended teacher challenge on the corresponding unmodified 3.22B student."""

import argparse
import json

from challenge import challenge
from host_snapshot import fingerprint
from infer import path_for
from inquiry import ROOT
from skills_probe import LAB, evaluate, load_engine
from teacher_report import scores

TRIALS = {
    "from_nemotron": "student_guided_budget",
    "core": "core_guided_budget",
    "from_reference": "reference_guided_budget",
}


def main(model):
    questions = challenge()
    teacher = ROOT / "deliberate-pairs.json"
    scores(json.loads(teacher.read_text()), questions)
    path = ROOT / TRIALS[model] / "pairs.json"
    if path.exists():
        scores(json.loads(path.read_text()), questions)
        return
    engine = load_engine(model)
    identity = fingerprint(engine.model)
    if (
        model != "core"
        and identity != json.loads((LAB / model / "export.json").read_text())["digest"]
    ):
        raise ValueError("Student checkpoint changed")
    print("Model fingerprint", model, identity, flush=True)
    # The exported Core starts with an empty guidance string. An explicit system
    # message also suppresses the tokenizer's default reasoning-format instructions.
    engine.guidance = "\n\n" + (path_for("student") / "SYSTEM_PROMPT.txt").read_text()
    engine.thinking = True
    tmp = path.with_suffix(".tmp")
    evaluate(engine, questions, tmp, budget=768)
    data = json.loads(tmp.read_text())
    scores(data, questions)
    print(
        "nonempty final answers",
        sum(bool(r["pred"].strip()) for r in data["rows"]),
        flush=True,
    )
    tmp.replace(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", nargs="?", choices=TRIALS, default="from_nemotron")
    main(parser.parse_args().model)
