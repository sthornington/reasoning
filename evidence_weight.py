"""Compare four-state matching loss with full-reply and quiet-site controls."""

import math

import evidence_match as e
from inquiry import write
from skills_probe import digest
from width_study import read

m, t, x = e.m, e.t, e.x
SOURCE = e.SOURCE
DONE = m.ROOT / "matched-edits.json"
CONTRAST, PLAIN, QUIET = m.MATCH
FREE = (SOURCE, *m.MATCH)


def config():
    data = e.checked()
    if e.b.BATCH != 4 or e.prefix.STEPS != 4:
        raise ValueError("Changed quartet update budget")
    return {
        "version": 1,
        "base": e.config()["source"],
        "study": digest(data),
        "prompts": e.PROMPTS,
        "tokens": e.TOKENS,
        "steps": e.prefix.STEPS,
        "sites": {
            k: data["sites"]["quiet" if k == QUIET else "selected"] for k in m.MATCH
        },
    }


def penalty(values, lengths, offset):
    """A uniform bias toward requesting the web earns no advantage."""
    import torch
    import torch.nn.functional as F

    if len(lengths) != 4 or offset % 4 or not 0 <= offset < e.COUNT:
        raise ValueError("Expected one aligned batch of four")
    if offset >= e.QUADS * 4:
        return values.new_zeros(())
    starts = torch.stack(
        [seq[0, [e.WEB, e.YES, e.NO]] for seq in values.split(lengths)]
    )
    return 4 * F.softplus(1 - e.contrast(e.gap(starts))).sum()


def execute(engine, gg, cfg):
    groups = e.examples()
    encoded = e.encoded(engine.tok)
    panels = [
        e.prefix.lessons.payload(engine.tok, rows, "cuda", count=e.COUNT)
        for rows in groups
    ]
    prompts = [e.batch(rows, engine.tok.pad_token_id, "cuda") for rows in encoded]
    body = t.core.backbone_of(engine)
    values = {}

    def inspect(k):
        values[k] = [e.measure(engine, x.forward(body, p)) for p in prompts]

    objectives = {CONTRAST: penalty, PLAIN: None, QUIET: penalty}
    data = e.prefix.run_updates(
        engine, gg, cfg, SOURCE, encoded[0], panels, objectives, inspect
    )
    return {**data, "contrast": values}


def validate(cfg, data):
    e.prefix.validate_updates(cfg, data, m.MATCH, SOURCE, e.COUNT)
    original = e.checked()
    values = data["contrast"]
    if set(values) != set(FREE) or values[SOURCE] != [
        original[k]["baseline"] for k in ("fit", "check")
    ]:
        raise ValueError("Original record contrast did not reproduce")
    for pair in values.values():
        if len(pair) != 2 or any(
            len(v) != e.QUADS or not all(math.isfinite(x0) for x0 in v) for v in pair
        ):
            raise ValueError("Changed agreement measurement")


def checked():
    doc = read(DONE)
    cfg = config()
    if doc["config"] != cfg or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed evidence edits")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    from campaign import Work

    return Work("match-edit", DONE, ("./torch-run", "evidence_weight.py"), (e.MAP,))


def run():
    import torch

    import card_focus

    cfg = config()
    torch.set_num_threads(2)
    if m.checksum(m.path(SOURCE)) != cfg["base"]["sha256"]:
        raise ValueError("Wrong source deployment")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = execute(engine, gg, cfg)
    if config() != cfg or any(
        m.checksum(m.path(k)) != v["sha256"]
        for k, v in {SOURCE: cfg["base"], **data["files"]}.items()
    ):
        raise ValueError("File or input changed")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
