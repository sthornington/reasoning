"""Separate rounding in the final logits from rounding throughout the network."""

from contextlib import ExitStack
from pathlib import Path

import dense_cue_map as m
from binding_portable import checksum
from width_study import read

DONE = m.ROOT / "arithmetic.json"
HEAD, FULL = "head", "full"
ORDER = ("baseline", *m.PATCHES)


def config():
    return {
        "script": checksum(Path(__file__)),
        "frozen": read(m.DONE)["digest"],
        "source": m.config(),
    }


def head_scores(h, w, labels):
    import torch
    import torch.nn.functional as F

    if h.ndim != 2 or len(h) != len(labels) or w.shape != (2, h.shape[1]):
        raise ValueError("Unexpected head input")
    a, b = F.linear(h.float(), w.float()).unbind(-1)
    return ((a - b) * torch.where(labels == m.YES, 1, -1)).tolist()


def measure(engine, batches, plan, full=False):
    import torch

    head = engine.model.lm_head
    expected = torch.float32 if full else torch.bfloat16
    if head.weight.dtype != expected or head.bias is not None:
        raise ValueError("Unexpected readout")
    perm = torch.randperm(m.H, generator=torch.Generator().manual_seed(m.SEED)).cuda()
    raw = {k: [] for k in ORDER}
    corrected = {k: [] for k in ORDER}
    cols = head.weight[[m.YES, m.NO]]
    activations = []

    def capture(_module, args):
        activations.append(args[0].detach())

    with ExitStack() as hooks:
        if not full:
            hooks.enter_context(head.register_forward_pre_hook(capture))
        for batch in batches:
            labels = batch[1][2]
            base, terms = m.measure(engine, batch, False)
            rows = {"baseline": base}
            for name, changes in m.shifts(terms, plan, perm).items():
                rows[name] = m.remove(engine, batch, changes)
            if list(rows) != list(ORDER) or not torch.equal(
                base, m.q.forward(engine, batch)
            ):
                raise ValueError("Intervention replay changed")
            if not full and len(activations) != len(ORDER) + 1:
                raise ValueError("Lost hidden states")
            for j, arm in enumerate(ORDER):
                raw[arm].append(m.summary(rows[arm], labels))
                if not full:
                    state = activations[j]
                    if state.dtype != expected or state.shape != (m.BATCH, m.f.H):
                        raise ValueError("Wrong final state")
                    corrected[arm].append(head_scores(state, cols, labels))
            activations.clear()
    return raw, corrected


def records(file=DONE):
    import math

    data = m.c.load(file, config())
    m.validate_scores(data[FULL], m.cases.CHECK, ORDER)
    if set(data[HEAD]) != set(ORDER) or any(
        len(rows) != 8
        or any(
            len(block) != m.BATCH or not all(map(math.isfinite, block))
            for block in rows
        )
        for rows in data[HEAD].values()
    ):
        raise ValueError("Incomplete head remeasurement")
    return data


def main():
    import torch

    if DONE.exists():
        return records()
    cfg = config()
    study = m.records()
    _, engine = m.f.d.load_parent()
    model = engine.model
    fp = m.q.m.base.fingerprint(model)
    batches = list(m.encode(engine, m.panels()[m.cases.CHECK]))
    with torch.no_grad():
        original, head = measure(engine, batches, study["plan"])
        if original != study["replication"]:
            raise ValueError("BF16 run did not reproduce")
        print("Verified BF16 and head measurements", flush=True)
        changed = []
        try:
            for p in model.parameters():
                if p.dtype == torch.bfloat16:
                    changed.append(p)
                    p.data = p.data.float()
                elif p.dtype != torch.float32:
                    raise ValueError("Unexpected weight type")
            full, _ = measure(engine, batches, study["plan"], True)
        finally:
            for p in changed:
                p.data = p.data.bfloat16()
        if [m.summary(m.q.forward(engine, b), b[1][2]) for b in batches] != original[
            "baseline"
        ]:
            raise ValueError("Failed restoration of original precision")
    if fp != m.q.m.base.fingerprint(model) or config() != cfg:
        raise ValueError("Model or inputs changed")
    m.c.save(DONE, cfg, {HEAD: head, FULL: full}, records)
    print("Verified precision checks and rollback", flush=True)


def job():
    from campaign import Work

    return Work(
        "cue-product-arithmetic",
        DONE,
        ("./torch-run", "dense_cue_precision.py"),
        (m.DONE,),
    )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        main()
