"""Separate early and late exchanges by crossing physical cuts and last-token effects."""

import math
from contextlib import contextmanager
from functools import lru_cache
from statistics import mean

import gate_trial as g
import preserve_search as s
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t = s.t
MOVES = [[7, 7, 8], [25, 6, 31]]
EARLY = "track-24-earlyweb"
LATE = "track-24-lateweb"
BOTH = s.keys("14B")[1]
FILES = (s.BASE, EARLY, LATE, BOTH)
DONE = t.ROOT / "web-cross.json"
LABELS = ("Catalog", "Reworded")
TOKENS = "e7dd2c33fb95674e83e3478607d8942475b0d05270e50ca20925a82313294cf4"


@lru_cache(maxsize=2)
def prompts(variant):
    cat = read(g.h.x.h.SNAPSHOT)
    rows = []
    for q in sorted(g.panel(), key=lambda v: (v["name"], v["above"], v["condition"])):
        if q["condition"] not in ("mismatch", "reading"):
            continue
        if variant:
            word = "at least" if q["above"] else "below"
            q = {
                **q,
                "q": f"Was the peak worldwide earthquake magnitude {word} 7.2 during the sampling month of the {q['name']} exhibit?",
                "others": q["others"][::-1],
            }
        rows.append(q)
    for a, b in zip(rows[::2], rows[1::2], strict=True):
        if (
            a["condition"] != "mismatch"
            or b["condition"] != "reading"
            or a["observation"] == b["observation"]
            or any(a[k] != b[k] for k in ("name", "q", "others", "month", "above"))
        ):
            raise ValueError("Unmatched observations")
    ps = [g.render(q, [], cat) for q in rows]
    if (
        len(ps) != 48
        or len(set(ps)) != 48
        or (variant and set(ps) & set(prompts(False)))
    ):
        raise ValueError("Unpaired questions")
    return ps


def encode(tok):
    u = s.u
    seq = [u.a.s.live.pr.tokenize(tok, prompts(j))["direct"] for j in (0, 1)]
    if digest(seq) != TOKENS:
        raise ValueError("Changed pairs " + digest(seq))
    return seq


def inputs():
    cfg, arms = s.inputs("14B")
    source = read(s.marker("14B"))
    files = s.verify("14B", source, cfg, arms)
    base = files[s.BASE]["drop"]
    if s.u.changes(base, files[BOTH]["drop"]) != MOVES:
        raise ValueError("Changed common pair")
    for teacher in s.ARMS:
        meta, _ = s.inputs(teacher)
        if any(m not in meta["moves"] for m in MOVES):
            raise ValueError("Not shared across guides")
    return (
        {
            **t.spec(24),
            "starting": source["digest"],
            "exchanges": MOVES,
            "inputs": TOKENS,
            "arms": list(FILES),
            "prompts": digest([prompts(j) for j in (0, 1)]),
        },
        files,
        source["data"]["options"],
    )


@contextmanager
def capture(engine, rows, ends, cache, transfer=None):
    def hook(module, args, out):
        if cache:
            raise ValueError("Repeated final projection")
        value = out[rows, ends]
        cache.append(value)
        if transfer is None:
            return None
        original, changed, mode = transfer
        if mode == "restore":
            new = original
        elif mode == "paired":
            new = transplant(value, original, changed)
        else:
            raise ValueError("Invalid intervention")
        updated = out.clone()
        updated[rows, ends] = new
        return updated

    module = t.core.layers_of(engine)[-1].mlp.down_proj
    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def transplant(value, original, changed):
    if len(value) % 2 or value.shape != original.shape or value.shape != changed.shape:
        raise ValueError("Bad pairing")
    shift = (changed.float() - original.float()).view(-1, 2, value.shape[-1]).flip(1)
    return (value.float() + shift.flatten(0, 1)).to(value.dtype)


def measure(engine, seq, transfer=None):
    import torch

    u = s.u
    web = list(u.a.h.WEB)
    other = [*u.a.h.FACT, *u.a.s.n.base.s.ANSWER]
    states = []
    values = []
    for i in range(0, len(seq), 12):
        part = seq[i : i + 12]
        x = torch.nn.utils.rnn.pad_sequence(
            [torch.tensor(v) for v in part],
            batch_first=True,
            padding_value=engine.tok.pad_token_id,
        ).to("cuda")
        rows = torch.arange(len(x), device=x.device)
        ends = x.new_tensor([len(v) - 1 for v in part])
        record = []
        patch = (
            None
            if transfer is None
            else (transfer[0][i : i + 12], transfer[1][i : i + 12], transfer[2])
        )
        with capture(engine, rows, ends, record, patch):
            pred = s.f.z.w.logits(engine, (x, (rows, ends)))
        states.append(record[0])
        margin = pred[:, web].logsumexp(1) - pred[:, other].logsumexp(1)
        values.extend(
            [
                [x, y in web]
                for x, y in zip(margin.tolist(), pred.argmax(1).tolist(), strict=True)
            ]
        )
    return values, torch.cat(states)


def outcomes(panel):
    expected = {*FILES, "early-paired", "base-paired"}
    if set(panel) != expected:
        raise ValueError("Missing effects")
    for values in panel.values():
        if len(values) != 48 or not all(
            math.isfinite(v) and type(w) is bool for v, w in values
        ):
            raise ValueError("Changed scores")
    return {
        k: [
            *(mean(v for v, _ in rows[j::2]) for j in (0, 1)),
            *(sum(w for _, w in rows[j::2]) for j in (0, 1)),
        ]
        for k, rows in panel.items()
    }


def deltas(panel):
    values = outcomes(panel)

    def subtract(a, b):
        return [values[a][i] - values[b][i] for i in (0, 1)]

    early = subtract(EARLY, s.BASE)
    late = subtract(LATE, s.BASE)
    joint = subtract(BOTH, s.BASE)
    interaction = [joint[i] - early[i] - late[i] for i in (0, 1)]
    tests = []
    for before, after, label in (
        (s.BASE, LATE, "base-paired"),
        (EARLY, BOTH, "early-paired"),
    ):
        real = subtract(after, before)
        paired = subtract(label, before)
        tests.append(
            (mean(real), mean(paired), real[0] - real[1], paired[0] - paired[1])
        )
    return (early, late, joint, interaction), tests


def verify(doc, cfg, files, prior):
    data = doc["data"]
    if (
        cfg != doc["config"]
        or digest(data) != doc["digest"]
        or set(data["scores"]) != set(LABELS)
        or set(data["edits"]) != {EARLY, LATE}
    ):
        raise ValueError("Wrong comparison")
    for panel in data["scores"].values():
        outcomes(panel)
    original = files[s.BASE]["drop"]
    for k, move in zip((EARLY, LATE), MOVES, strict=True):
        item = data["edits"][k]
        plan = s.u.move(original, move)
        old = next(
            v["score"]
            for v in prior
            if len(v["indices"]) == 1
            and v["indices"][0] == doc["data"]["order"].index(move)
        )
        if (
            item["drop"] != plan
            or item["physical"][0] != old
            or len(item["physical"]) != 2
        ):
            raise ValueError("Inconsistent single")
        s.p.metrics(item["physical"][1])
        manifest = {
            **t.spec(24),
            "format": k,
            "sha256": item["sha256"],
            "plan": digest([{k: {"drop": v}} for v in plan]),
        }
        if (
            t.path(k).stat().st_size != cfg["bytes"]
            or read(t.path(k).with_suffix(".json")) != manifest
        ):
            raise ValueError("Bad physical file")
    if data["order"] != s.u.changes(original, files[s.f.keys(24, "14B")[0]]["drop"]):
        raise ValueError("Changed order")
    if (
        len(
            {x["sha256"] for x in [files[s.BASE], files[BOTH], *data["edits"].values()]}
        )
        != 4
    ):
        raise ValueError("Repeated cut")
    return data


def checked(k):
    cfg, files, prior = inputs()
    return {**cfg, **verify(read(DONE), cfg, files, prior)["edits"][k]}


def run():
    import torch

    import card_focus

    torch.set_num_threads(2)
    cfg, files, _ = inputs()
    base = files[s.BASE]["drop"]
    order = s.u.changes(base, files[s.f.keys(24, "14B")[0]]["drop"])
    if checksum(t.b.o.path(t.b.SOURCE)) != cfg["parent"] or any(
        checksum(t.path(k)) != files[k]["sha256"] for k in (s.BASE, BOTH)
    ):
        raise ValueError("Changed original")
    with torch.no_grad(), card_focus.deployed(t.b.SOURCE) as (engine, gg):
        folds = s.p.prepare(engine)
        seq = encode(engine.tok)
        data = {"order": order, "edits": {}, "scores": {k: {} for k in LABELS}}
        prior_scores = s.p.measure(engine, folds[0])
        with t.rollback(engine) as orig:
            layers = t.core.layers_of(engine)
            if len(layers) != 26:
                raise ValueError("Incorrect final layer")

            def install(plan):
                for layer, w, drop in zip(layers, orig, plan, strict=True):
                    t.core.assign(layer, t.gather(w, drop, t.b.BLOCK))

            for k, move in zip((EARLY, LATE), MOVES, strict=True):
                drops = s.u.move(base, move)
                install(drops)
                scores = [s.p.measure(engine, f) for f in folds]
                sha = t.save_reload(engine, gg, k, drops)
                if scores != [s.p.measure(engine, f) for f in folds]:
                    raise ValueError("Reload changed diagnostic")
                data["edits"][k] = {"drop": drops, "physical": scores, "sha256": sha}
                print(k, "verified", flush=True)
            models = files | data["edits"]
            for label, items in zip(LABELS, seq, strict=True):
                panel = data["scores"][label]
                for before, after, key in (
                    (s.BASE, LATE, "base-paired"),
                    (EARLY, BOTH, "early-paired"),
                ):
                    install(models[before]["drop"])
                    panel[before], u = measure(engine, items)
                    install(models[after]["drop"])
                    panel[after], v = measure(engine, items)
                    if measure(engine, items, (u, v, "restore"))[0] != panel[before]:
                        raise ValueError("Restoring the last output failed")
                    install(models[before]["drop"])
                    panel[key], _ = measure(engine, items, (u, v, "paired"))
                    if measure(engine, items)[0] != panel[before]:
                        raise ValueError("Patch persisted")
                print(label, "checked", flush=True)
        if s.p.measure(engine, folds[0]) != prior_scores:
            raise ValueError("Rollback changed original")
    doc = {"config": cfg, "data": data, "digest": digest(data)}
    verify(doc, *inputs())
    write(DONE, doc)


def job():
    from campaign import Work

    return Work(
        "web-cross",
        DONE,
        ("./torch-run", "web_exchange.py"),
        (s.marker("14B"), s.f.marker(24, "8B")),
    )


if __name__ == "__main__":
    run()
