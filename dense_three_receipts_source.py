"""Uncompressed 3B control with the same greedy budget and the same observation rules."""

import sys
from functools import cache
from pathlib import Path

import dense_three_blind_source as prior
import dense_three_receipts_open as q
from binding_portable import checksum
from dense_action_parent import isolated

SCRIPT = Path(__file__)
DIRECT = prior.ref.DIRECT


@cache
def stage(s):
    template = q.reference(s)
    runner = isolated(prior.ref)
    runner.panel = template.panel
    runner.ROOT = q.ROOT / "original" / s

    def config(m):
        return {
            **prior.config(m),
            "script": checksum(SCRIPT),
            "engine": checksum(prior.SCRIPT),
            "cases": prior.ref.digest(q.panel(s)),
            "panel": checksum(q.SCRIPT),
            "requests": q.validate(),
            "split": s,
        }

    runner.config = config
    return runner


def job():
    from campaign import Work

    return Work(
        "receipts-open-original",
        stage(q.SHIFT).marker(DIRECT),
        ("./torch-run", SCRIPT.name),
        (prior.DONE, q.t.marker(q.t.GPU)),
    )


def run():
    import torch

    from rule_cross import signature

    torch.set_num_threads(3)
    if signature(prior.ROLE) != prior.SOURCE:
        raise ValueError("Changed original model")
    model = prior.FullModel(prior.infer.Student(role=prior.ROLE, direct=True))
    for s in q.TEST:
        m = stage(s)
        m.ROOT.mkdir(parents=True, exist_ok=True)
        m.run(DIRECT, model)
        m.checked(DIRECT)
        print("Verified original free response", s, flush=True)


if __name__ == "__main__":
    if len(sys.argv) != 1:
        raise ValueError("Wrong comparison")
    run()
