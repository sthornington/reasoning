"""Causal measurement of the 14B student's decision to refresh a reading."""

import math

import evidence_match_live as live
import gain_routes as routes
import rule_cross as cross
from inquiry import write
from skills_probe import digest
from width_study import read

e, m = routes.e, routes.m
DONOR = cross.FOURTEEN
DONE = m.ROOT / "record-donor.json"
SIZE = e.QUADS * 4


def config():
    if digest(e.examples()) != e.PROMPTS:
        raise ValueError("Record prompts changed")
    return {
        "version": 1,
        "model": DONOR.source,
        "depth": DONOR.depth,
        "prompts": e.PROMPTS,
        "tokens": e.TOKENS,
        "limit": 24,
        "batch": cross.BATCH,
        "labels": list(routes.LABELS),
    }


def inputs(engine):
    import action_bridge

    groups = action_bridge.token_ids(engine)
    ids = [sorted(groups[k]) for k in routes.LABELS]
    if engine.model.lm_head.bias is not None or not all(
        v in g for v, g in zip((e.WEB, e.YES, e.NO), ids[1:], strict=True)
    ):
        raise ValueError("Unexpected action head")
    return ids, [
        [e.batch(rows[j:], engine.tok.pad_token_id, "cuda") for j in (0, SIZE)]
        for rows in e.encoded(engine.tok)
    ]


def differences(gaps):
    if len(gaps) != SIZE or not all(map(math.isfinite, gaps)):
        raise ValueError("Missing decision gaps")
    return [
        (b + c - a - d) / 2
        for a, b, c, d in (gaps[i : i + 4] for i in range(0, SIZE, 4))
    ]


def measure(engine, ids, hidden):
    import torch

    head = engine.model.lm_head
    logits = torch.stack(
        [(hidden.float() @ head.weight[idx].float().T).amax(1) for idx in ids], 1
    )
    gaps = (logits[:SIZE, 1] - logits[:SIZE, [0, 2, 3]].amax(1)).tolist()
    choices = [routes.action(v, ids) for v in head(hidden).argmax(1).tolist()]
    return {"contrast": differences(gaps), "actions": choices}


def capture(body, pair):
    import torch

    return torch.cat([e.x.forward(body, v) for v in pair])


def probe(engine, ids, pair):
    """One intervention at a time at the last MLP, including a joint swap."""
    import torch

    body = e.t.core.backbone_of(engine)
    before = capture(body, pair)
    result = measure(engine, ids, before)
    for kind in e.FLIPS:
        with body.layers[-1].mlp.register_forward_hook(e.exchange(pair[0][1], kind)):
            changed = e.x.forward(body, pair[0])
            result[kind] = measure(engine, ids, changed)["contrast"]
    if not torch.equal(before, capture(body, pair)):
        raise ValueError("Final layer intervention rollback failed")
    return result


def validate(records, swaps=True):
    if len(records) != 2:
        raise ValueError("Missing calibration or check group")
    for group in records:
        keys = ["contrast", *(e.FLIPS if swaps else ())]
        if set(group) != {"actions", *keys} or any(
            len(group[k]) != e.QUADS or not all(map(math.isfinite, group[k]))
            for k in keys
        ):
            raise ValueError("Missing crossed conditions")
        routes.scores(group["actions"])


def checked():
    doc = read(DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed donor records")
    validate(data["panels"])
    live.score(data["answers"])
    return data


def job():
    import rule_baseline
    from campaign import Work

    return Work(
        "record-donor-14b",
        DONE,
        ("./torch-run", "record_donor.py"),
        (rule_baseline.DONE, e.MAP),
    )


def run():
    import torch

    torch.set_num_threads(3)
    cfg = config()
    if cross.signature(DONOR.role) != DONOR.source:
        raise ValueError("Unexpected donor snapshot")
    engine = cross.infer.Student(role=DONOR.role, direct=True)
    engine.model.requires_grad_(False)
    if len(e.t.core.layers_of(engine)) != DONOR.depth:
        raise ValueError("Wrong donor")
    with torch.no_grad():
        ids, panels = inputs(engine)
        records = [probe(engine, ids, v) for v in panels]
        validate(records)
        prompts = [(v["system"], v["user"]) for group in e.examples() for v in group]
        replies = cross.Batches(engine).generate(prompts, cfg["limit"])
        answers = [[text if done else "", n, done] for text, n, done in replies]
    print(
        "Donor actions",
        [routes.scores(v["actions"]) for v in records],
        live.score(answers),
    )
    data = {"panels": records, "answers": answers}
    if config() != cfg:
        raise ValueError("Donor protocol changed")
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
