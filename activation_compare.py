"""Replay the locked probes on a second checkpoint without selecting new sites."""

import argparse
import json

from activation_map import OUT, baselines, compare, modules
from activation_surgery import full_answers, span
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import LAB, load_engine


def replay(engine, label):
    import torch

    scan = json.loads((OUT / "map.json").read_text())
    heads = json.loads((OUT / "heads.json").read_text())
    assert scan["model"] == heads["model"]
    expected = json.loads((LAB / label / "export.json").read_text())["digest"]
    assert fingerprint(engine.model) == expected
    blocks = dict(modules(engine))
    data = {"model": expected, "reference": scan["model"], "results": {}}
    for wording in ("familiar", "variant"):
        batches, base = baselines(engine, "replicate", wording)
        original = json.loads((OUT / (wording + ".json")).read_text())
        assert original["baseline"]["digest"] == base["digest"]
        rows = {key: compare(engine, batches, blocks[key]) for key in scan["selection"]}
        for role, h in heads["selection"].items():
            rows[role] = compare(
                engine, batches, blocks[heads["key"]], channels=span(h, heads["width"])
            )
        for key, r in rows.items():
            print(
                label,
                wording,
                key,
                round(sum(r["contrast"]) / len(r["contrast"]), 4),
                flush=True,
            )
        data["results"][wording] = {
            "baseline": base,
            "rows": rows,
            "decisions": full_answers(engine, wording),
        }
        for batch, original_logits in batches:
            from activation_map import forward

            assert torch.equal(original_logits, forward(engine, batch)[0])
    assert fingerprint(engine.model) == expected
    write(OUT / (label + ".json"), data)


if __name__ == "__main__":
    import torch

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "label", choices=["iq_varied_1917", "iq_varied_7093", "iq_program_7093"]
    )
    name = p.parse_args().label
    with torch.inference_mode():
        replay(load_engine(name), name)
