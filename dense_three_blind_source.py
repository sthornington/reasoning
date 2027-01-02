"""Uncompressed local 3B comparison using identical task and turn validation."""

import sys
from functools import cache
from pathlib import Path

import dense_three_blind_teacher as ref
import infer
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
ROLE = "student"
SOURCE = "04910e002906443ae3a4d865fc223c39c111b985f8f012cddb79e3c25356b934"
ROOT = ref.ROOT / "source-3b"
DONE = ROOT / "direct.json"


def config(mode):
    if mode != ref.DIRECT:
        raise ValueError("Expected direct decoding")
    return {
        "script": checksum(SCRIPT),
        "validation": checksum(ref.SCRIPT),
        "inference": checksum(Path(infer.__file__)),
        "panel": checksum(ref.panel.SCRIPT),
        "cases": ref.digest(ref.panel.panel()),
        "mode": mode,
        "budget": ref.limit(mode),
        "batch": ref.BATCH,
        "model": list(infer.MODELS[ROLE]),
        "source": SOURCE,
    }


@cache
def stage():
    # Keep the sealed teacher's files and model identity unchanged.
    m = isolated(ref)
    m.ROOT, m.config = ROOT, config
    if m.marker(ref.DIRECT) != DONE or m.marker(ref.DIRECT) == ref.marker(ref.DIRECT):
        raise ValueError("Uncontrolled output path")
    return m


class FullModel:
    def __init__(self, engine):
        self.engine = engine
        self.thinking = False

    def generate(self, prompts, budget):
        if self.thinking or self.engine.thinking or budget != ref.limit(ref.DIRECT):
            raise ValueError("Changed direct comparison")
        # infer.Student excludes the stop token from length. Count it as the
        # free-running teacher and compact student do.
        return [
            (text, length + int(done), done)
            for text, length, done in self.engine.generate(prompts, budget)
        ]


def checked():
    return stage().checked(ref.DIRECT)


def job():
    from campaign import Work

    return Work(
        "blind-source-3b", DONE, ("./torch-run", SCRIPT.name), (ref.marker(ref.LONG),)
    )


def run():
    import torch

    from rule_cross import signature

    torch.set_num_threads(3)
    if signature(ROLE) != SOURCE:
        raise ValueError("Changed full 3B reference")
    ROOT.mkdir(parents=True, exist_ok=True)
    model = FullModel(infer.Student(role=ROLE, direct=True))
    stage().run(ref.DIRECT, model)
    checked()
    print("Verified uncompressed 3B comparison", flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise ValueError("Unrecognized reference")
    run()
