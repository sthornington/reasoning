"""Same archive, action grammar and budget with instructions that describe how to use the tool."""

import argparse

from challenge import challenge
from inquiry import ROOT, RULE, cases, demonstrate, measure
from skills_probe import evaluate, load_engine
from teach_large import LargeTeacher

GUIDE = """You are the operator of a searchable archive. Your reply is executed immediately. Choose the NEXT action.
If required information is unavailable and you have searches left, issue a search. Use the most specific entity or series name to look up the missing record. A directory pointer points to a different record. Do not guess a report number. Do not search when sufficient evidence is present.
Use one of these exact formats, without punctuation or explanation.
SEARCH Name
A 123
B 123
UNKNOWN
The three digits must be the actual report number. Compare only values under the requested conditions. A correction overrides the earlier value it replaces. Use UNKNOWN only after exhausting the available searches with insufficient evidence."""


class Guided:
    def __init__(self, engine):
        self.engine = engine

    def generate(self, prompts, budget):
        assert all(system == RULE for system, _ in prompts)
        return self.engine.generate([(GUIDE, q) for _, q in prompts], budget)


def run(model):
    if model == "teacher":
        engine = LargeTeacher(context=1536)
        name = "strong"
    else:
        engine = load_engine(model)
        name = "strong-" + model
    guided = Guided(engine)
    measure(guided, cases("dev"), ROOT / f"{name}-dev.json")
    if model == "teacher":
        demonstrate(guided, ROOT / "strong-demonstrations.json")
    for part in ("test", "confirm"):
        measure(guided, cases(part), ROOT / f"{name}-{part}.json")
    if model == "teacher":
        # A separate generous budget for the strongest comparison.
        # The existing engine only returns the final response, never private traces.
        engine.thinking = True
        path = ROOT / "deliberate-pairs.json"
        if not path.exists():
            evaluate(engine, challenge(), path, budget=768)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model")
    run(p.parse_args().model)
