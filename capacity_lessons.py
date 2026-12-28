"""Select FFN widths by interventions scored on complete, verified 120B responses."""

import math
from statistics import mean

import capacity_cross as cross
from inquiry import write
from skills_probe import digest
from width_study import read

m, t = cross.m, cross.t
x = m.x
SEQ, ALONE, FIRST = m.LESSON
DONE = m.ROOT / "lessons.json"
TASKS = ("Verdict", "Database", "Web", "Logic", "Letters")
PER = 12
COUNT = PER * len(TASKS)


def examples():
    import action_targets as actions
    import card_order_fit as cards
    import rule_fit as rules

    tools = actions.examples()
    names = [q["name"] for q, *_ in cards.lessons()]
    if len(set(names)) != 12 or any(
        a != b0 for a, b0 in zip(names[::2], names[1::2], strict=True)
    ):
        raise ValueError("Exhibit split must keep both directions")
    data, hits = rules.r.checked("teacher", "train")
    pairs = rules.paired(rules.r.panels()["train"], data["rows"], hits)
    groups = [tools[i : i + 24] for i in range(0, 72, 24)]
    for domain in rules.r.DOMAINS:
        selected = {}
        for pair in pairs:
            stem = pair[0][0].rsplit("-", 2)[0]
            if stem.split("-")[1] == domain:
                selected.setdefault(stem, pair)
        groups.append(
            [
                {"system": rules.r.live.DIRECT, "user": q, "gold": answer}
                for pair in list(selected.values())[:12]
                for _, q, answer in pair
            ]
        )
    if (
        len(groups) != len(TASKS)
        or any(len(g) != 24 for g in groups)
        or len({r["user"] for g in groups for r in g}) != 120
    ):
        raise ValueError("Missing or repeated teacher lessons")
    return [[r for g in groups for r in g[i : i + PER]] for i in (0, PER)]


LESSONS = "92dcc9c42886413df2fa0197e766af8d3505f98d13916fc113ebfc4b6a8607c5"


def config():
    if digest(examples()) != LESSONS:
        raise ValueError("Teacher calibration changed")
    controls = cross.checked()
    return {
        **m.config(),
        "version_lesson": 1,
        "examples": LESSONS,
        "raw": {k: m.w.d.checked(k)["sha256"] for k in (cross.HI, cross.LO)},
        "reference": controls["files"][cross.FULL],
    }


def payload(tok, rows, device, *, count=COUNT):
    import torch

    import portable_reasoning as pr
    import transfer

    encoded = [transfer.encode(tok, r) for r in rows]
    check = pr.tokenize(tok, [(r["system"], r["user"]) for r in rows])["direct"]
    if len(rows) != count or [p for p, _ in encoded] != check:
        raise ValueError("Wrong deployment template")
    seq, positions, targets = [], [], []
    for i, (prompt, goal) in enumerate(encoded):
        if len(goal) < 2 or goal[-1] != 2 or 2 in goal[:-1] or not prompt:
            raise ValueError("Incomplete teacher target")
        seq.append(torch.tensor(prompt + goal[:-1], device=device))
        positions.extend((i, len(prompt) - 1 + j) for j in range(len(goal)))
        targets.extend(goal)
    ids = torch.nn.utils.rnn.pad_sequence(
        seq, batch_first=True, padding_value=tok.pad_token_id
    )
    row, col = ids.new_tensor(positions).T
    return (ids, (row, col)), ids.new_tensor(targets), tuple(len(g) for _, g in encoded)


def measure(head, hidden, targets, lengths):
    import torch
    import torch.nn.functional as F

    if sum(lengths) != len(targets) or len(hidden) != len(targets):
        raise ValueError("Mismatched target count")
    losses = torch.cat(
        [
            F.cross_entropy(head(z).float(), y, reduction="none")
            for z, y in zip(hidden.split(64), targets.split(64), strict=True)
        ]
    )
    if not torch.isfinite(losses).all():
        raise ValueError("Invalid reply likelihood")
    cuts = losses.split(lengths)
    return {
        "all": torch.stack([v.mean() for v in cuts]).tolist(),
        "first": torch.stack([v[0] for v in cuts]).tolist(),
    }


def choose(scores, start, field):
    # Each index denotes the layer narrowed. Keep the other one wide.
    narrow = min((start, start + 1), key=lambda i: (mean(scores[str(i)][field]), i))
    return narrow ^ 1


def plans(data, count=m.COUNT):
    return {
        key: [choose(data[kind], i, field) for i in range(0, count, 2)]
        for key, kind, field in (
            (SEQ, "sequence", "all"),
            (ALONE, "single", "all"),
            (FIRST, "single", "first"),
        )
    }


def scan(body, head, training, wide, narrow):
    import torch

    batch, labels, lengths = training
    cache, baseline = x.trace(body, batch)
    if not torch.equal(x.suffix(body, cache, batch[1], 0), baseline):
        raise ValueError("Cached baseline changed")
    scores = {"single": {}, "sequence": {}}
    n = len(body.layers)
    if n != len(wide) or n != len(narrow) or n % 2:
        raise ValueError("Layer count mismatch")

    def swap(i, matrices):
        t.core.assign(body.layers[i], matrices[i])

    for mode, outcomes in scores.items():
        fixed = []
        try:
            for start in range(n - 2, -1, -2):
                for i in (start, start + 1):
                    swap(i, narrow)
                    try:
                        hidden = x.suffix(body, cache, batch[1], i)
                        if i in (0, n // 2) and not torch.equal(
                            hidden, x.forward(body, batch)
                        ):
                            raise ValueError("Earlier choices changed the prefix")
                        outcomes[str(i)] = measure(head, hidden, labels, lengths)
                    finally:
                        swap(i, wide)
                if mode == "sequence":
                    chosen = choose(outcomes, start, "all") ^ 1
                    fixed.append(chosen)
                    swap(chosen, narrow)
                print(mode, start, flush=True)
            if mode == "sequence":
                final = measure(head, x.forward(body, batch), labels, lengths)
                if final != outcomes[str(fixed[-1])]:
                    raise ValueError("Final narrowing differed from the intervention")
        finally:
            for i in fixed:
                swap(i, wide)
        if not torch.equal(x.forward(body, batch), baseline):
            raise ValueError("Failed intervention rollback")
    return scores


def evaluate(engine, gg, cfg):
    import torch

    body = t.core.backbone_of(engine)
    head = engine.model.lm_head
    panels = [payload(engine.tok, rows, "cuda") for rows in examples()]
    train, held = panels
    parent = x.forward(body, train[0])
    files, losses = {}, {}

    def probe(panel):
        batch, labels, lengths = panel
        return measure(head, x.forward(body, batch), labels, lengths)

    with t.rollback(engine):
        wide, narrow = [m.w.matrices(gg, k) for k in cfg["raw"]]
        t.core.restore(engine, wide)
        scores = scan(body, head, train, wide, narrow)
        choices = plans(scores)
        books = [gg.GGUFReader(str(t.path(k))) for k in cfg["raw"]]
        for key, selected in choices.items():
            files[key] = m.export(gg, key, selected, cfg, books)
        for key in (*cfg["raw"], cross.FULL, *choices):
            if key in choices:
                direct = [
                    (wide if i in choices[key] else narrow)[i] for i in range(m.COUNT)
                ]
                t.core.restore(engine, direct)
                expected = x.forward(body, held[0])
                t.core.restore(engine, m.decode(gg, key))
                if not torch.equal(x.forward(body, held[0]), expected):
                    raise ValueError("Physical widths changed the selected response")
            elif key == cross.FULL:
                t.core.restore(engine, m.decode(gg, key))
            else:
                t.core.restore(engine, wide if key == cross.HI else narrow)
            losses[key] = [probe(p) for p in panels]
    if not torch.equal(parent, x.forward(body, train[0])):
        raise ValueError("Parent rollback failed")
    return {"scores": scores, "files": files, "wide": choices, "losses": losses}


def validate(cfg, data):
    def valid(v):
        if set(v) != {"all", "first"} or any(
            len(y) != COUNT or not all(0 <= z < math.inf for z in y) for y in v.values()
        ):
            raise ValueError("Invalid per-reply score")

    scores = data["scores"]
    if set(scores) != {"sequence", "single"}:
        raise ValueError("Missing intervention pass")
    for trial in scores.values():
        if set(trial) != set(map(str, range(m.COUNT))):
            raise ValueError("Incomplete layer scan")
        for v in trial.values():
            valid(v)
    files = data["files"]
    choices = plans(scores)
    if choices != data["wide"] or set(files) != set(m.LESSON):
        raise ValueError("Width rule changed")
    if set(data["losses"]) != {*cfg["raw"], cross.FULL, *m.LESSON}:
        raise ValueError("Incomplete checks")
    for pair in data["losses"].values():
        if len(pair) != 2:
            raise ValueError("Missing calibration split")
        for scores0 in pair:
            valid(scores0)
    if data["losses"][SEQ][0] != scores["sequence"][str(choices[SEQ][0] ^ 1)]:
        raise ValueError("Changed training result")
    for key, meta in files.items():
        if (
            meta
            != {
                **cfg["reference"],
                "sha256": meta["sha256"],
                "widths": m.widths(choices[key]),
            }
            or len(meta["sha256"]) != 64
            or m.path(key).stat().st_size != meta["bytes"]
        ):
            raise ValueError("Unmatched cost")
        for other, info in files.items():
            if (meta["sha256"] == info["sha256"]) != (choices[key] == choices[other]):
                raise ValueError("Layout mismatch")


def checked():
    cfg = config()
    doc = read(DONE)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Changed teacher experiment")
    validate(cfg, doc["data"])
    return doc["data"]


def job():
    import rule_switch
    from campaign import Work

    return Work(
        "lesson-allocation",
        DONE,
        ("./torch-run", "capacity_lessons.py"),
        (cross.DONE, rule_switch.marker("teacher", "train")),
    )


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg = config()

    def verify():
        m.sources({"endpoints": cfg["raw"]})
        if m.checksum(m.path(cross.FULL)) != cfg["reference"]["sha256"]:
            raise ValueError("Wrong comparison layout")

    verify()
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        data = evaluate(engine, gg, cfg)
    verify()
    if cfg != config() or any(
        m.checksum(m.path(k)) != v["sha256"] for k, v in data["files"].items()
    ):
        raise ValueError("Changed deployments")
    validate(cfg, data)
    write(DONE, {"config": cfg, "data": data, "digest": digest(data)})
    checked()


if __name__ == "__main__":
    run()
