"""Can two heads transmit decision evidence that neither carries alone?"""

import json
import statistics

from activation_map import OUT, baselines, compare, modules
from activation_surgery import span
from inquiry import write


def synergy(pair, left, right):
    return [
        a - b - c
        for a, b, c in zip(
            pair["contrast"], left["contrast"], right["contrast"], strict=True
        )
    ]


def test_pair(engine, lock):
    import torch

    choices = lock["selection"]
    first = choices["peak"]
    control = choices["matched"]
    heads = sorted(
        range(len(lock["rows"])),
        key=lambda j: -statistics.fmean(lock["rows"][j]["contrast"]),
    )
    second = next(h for h in heads if h not in choices.values())
    width = lock["width"]
    mod = dict(modules(engine))[lock["key"]]

    def joint(j):
        return torch.tensor(
            [i * width + k for i in (first, j) for k in range(width)], device="cuda"
        )

    record = {"heads": [first, second, control], "results": {}}
    for wording in ("familiar", "variant"):
        batches, baseline = baselines(engine, "replicate", wording)
        stored = json.loads((OUT / f"{wording}.json").read_text())
        assert baseline == stored["baseline"]
        prior = json.loads((OUT / f"heads-{wording}.json").read_text())["rows"]
        runner = compare(engine, batches, mod, channels=span(second, width))
        pair = compare(engine, batches, mod, channels=joint(second))
        sham = compare(engine, batches, mod, channels=joint(control))
        record["results"][wording] = {
            "runner": runner,
            "pair": pair,
            "control": sham,
            "interaction": synergy(pair, prior["peak"], runner),
            "control_interaction": synergy(sham, prior["peak"], prior["matched"]),
        }
        print("Paired swaps", wording, statistics.fmean(pair["contrast"]), flush=True)
    write(OUT / "pair.json", record)
