"""Match arithmetic example counts and rehearse tool actions during both fits."""

import argparse
import json
import random

from arithmetic_plans import assess, examples, plan_prompt
from distill_answers import store
from host_snapshot import fingerprint
from inquiry import ROOT, cases, curriculum, measure, write
from local_archive import SYSTEM
from skills_probe import LAB, digest, load_engine
from transfer import fit

PARENT = "iq_program_1917"


def rows(mode):
    if mode not in ("answers", "plans"):
        raise ValueError(mode)
    data = []
    for r, program in examples("fit"):
        if mode == "plans":
            system, user = plan_prompt(r)
            gold = f"{program} = {r.answer}"
        else:
            system, user = SYSTEM, r.prompt
            gold = r.answer
        data.append(
            {
                "uid": r.uid,
                "kind": r.domain,
                "user": user,
                "system": system,
                "gold": gold,
            }
        )
    rehearsal = random.Random(7235).sample(curriculum(cases("fit")), 384)
    return data + rehearsal


if __name__ == "__main__":
    import torch
    from transformers.utils import logging

    logging.set_verbosity_error()
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["baseline", "plans", "answers"])
    p.add_argument("--seed", type=int, default=1917)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=0.00012)
    p.add_argument("--validate", action="store_true")
    args = p.parse_args()
    label = f"arith_{args.mode}_{args.seed}"
    if args.validate or args.mode == "baseline":
        model = PARENT if args.mode == "baseline" else label
        engine = load_engine(model)
        assert (
            fingerprint(engine.model)
            == json.loads((LAB / model / "export.json").read_text())["digest"]
        )
        assess(engine, label)
        measure(engine, cases("test"), ROOT / "arithmetic" / label / "decisions.json")
    else:
        out = LAB / label
        out.mkdir(parents=True, exist_ok=False)
        torch.manual_seed(args.seed)
        data = rows(args.mode)
        write(
            out / "training.json",
            {"settings": vars(args), "digest": digest(data), "n": len(data)},
        )
        engine = load_engine(PARENT)
        engine.model.requires_grad_(False)
        merges = fit(engine, data, args)
        for merge in merges:
            merge()
        del merge, merges
        store(engine, out)
