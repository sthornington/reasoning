"""Repeat the extended teacher challenge on the corresponding unmodified 3.22B student."""

import json

from challenge import challenge
from host_snapshot import fingerprint
from inquiry import ROOT
from skills_probe import LAB, evaluate, load_engine
from teacher_report import scores


def main():
    questions = challenge()
    teacher = ROOT / "deliberate-pairs.json"
    scores(json.loads(teacher.read_text()), questions)
    path = ROOT / "student_budget" / "pairs.json"
    if path.exists():
        scores(json.loads(path.read_text()), questions)
        return
    model = "from_nemotron"
    engine = load_engine(model)
    if (
        fingerprint(engine.model)
        != json.loads((LAB / model / "export.json").read_text())["digest"]
    ):
        raise ValueError("Student checkpoint changed")
    engine.thinking = True
    tmp = path.with_suffix(".tmp")
    evaluate(engine, questions, tmp, budget=768)
    scores(json.loads(tmp.read_text()), questions)
    tmp.replace(path)


if __name__ == "__main__":
    main()
