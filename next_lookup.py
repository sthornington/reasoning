"""Test a specific second lookup failure by transferring existing RMS scales."""

import math
from contextlib import contextmanager

import channel_deploy as d
from binding_portable import checksum
from host_snapshot import fingerprint
from inquiry import write
from skills_probe import digest
from width_study import read

f, base, b = d.s.focus, d.base, d.b
n, h, e = f.n, f.h, f.e
SOURCE = "rank-reply"
DONOR = "focus-fit-all"
ROOT = d.ROOT / "continue"
DONE = ROOT / "scales.json"
TRAINED = ROOT / "fit.json"
TRANSFERS = {
    "lookup-top": "Selected six",
    "lookup-random": "Random six",
    "lookup-all": "All 52",
}
FITS = {
    "lookup-fit-top": "Refit selected six",
    "lookup-fit-random": "Refit random six",
    "lookup-fit-all": "Refit all 52",
}
FILES = {**TRANSFERS, **FITS}
PANELS = ("discovery", "replication")
CONDITIONS = ("absent", "present", "other")


def completed(k):
    if k not in FILES:
        raise ValueError("Unknown lookup transfer")
    return TRAINED if k in FITS else DONE


def path(k):
    completed(k)
    return b.o.t.FOLDER / (k + ".gguf")


def questions(book, panel):
    if panel not in (*PANELS, "free") or len(book.TOPICS) != 12:
        raise ValueError("Unknown comparison")
    result = []
    for i in range(12):
        name, partner = book.TOPICS[i], book.TOPICS[i ^ 1]
        others = [book.TOPICS[(i - i % 2 + j) % 12] for j in (2, 3)]
        for above in (True, False) if panel == "free" else (bool((i // 2) % 2),):
            op = "at least" if above else "less than"
            if panel == "discovery":
                text = f"Exhibit {name}. Is the largest global earthquake magnitude in its sample month {op} 7.1?"
            elif panel == "replication":
                text = f"For the {name} exhibit, was the maximum global earthquake magnitude {op} 7.1 in the sample month?"
            else:
                text = f"Exhibit {name}. During the sample month, was the world's largest earthquake magnitude {op} 7.1?"
            for condition in CONDITIONS:
                supplied = {"present": name, "other": partner, "absent": None}[
                    condition
                ]
                result.append(
                    {
                        "uid": f"{i}-{int(above)}-{condition}",
                        "name": name,
                        "month": book.MONTHS[name],
                        "card": book.NUMBERS[name]
                        if hasattr(book, "NUMBERS")
                        else str(809 + i * 7),
                        "above": above,
                        "threshold": 7.1,
                        "condition": condition,
                        "others": others,
                        "observation": book.MONTHS.get(supplied),
                        "q": text,
                        "need": "catalog" if condition == "present" else "both",
                    }
                )
    return result


def render(q, history, catalog, directory):
    shown = [e.source_text(catalog, "facts", k, directory) for k in q["others"]]
    if q["observation"]:
        shown.append(e.source_text(catalog, "web", q["observation"], directory))
    custom = {**q, "need": "both", "q": "\n".join([q["q"], *shown])}
    return e.prompt(custom, history, catalog, directory)


def prompts(split):
    book, catalog = {
        "discovery": (e.task, read(e.SNAPSHOT)),
        "replication": (h.cards, read(h.SNAPSHOT)),
    }[split]
    return [
        render(q, [("facts", q["name"])], catalog, book) for q in questions(book, split)
    ]


def config():
    with b.o.t.source_snapshot():
        source = d.checked(SOURCE)
        donor = f.info(DONOR)
    if (
        source["parent"] != donor["parent"]
        or donor["vectors"] != 52
        or set(e.task.TOPICS) & set(h.cards.TOPICS)
        or set(e.task.MONTHS.values()) & set(h.cards.MONTHS.values())
    ):
        raise ValueError("Unmatched models or evidence")
    panels = [prompts(k) for k in PANELS]
    if len(set(panels[0] + panels[1])) != 72:
        raise ValueError("Repeated diagnostic")
    return {
        "version": 1,
        "parent": source["sha256"],
        "donor": donor["sha256"],
        "parameters": source["parameters"],
        "bytes": source["bytes"],
        "seed": f.SEED,
        "per_kind": f.PER_KIND,
        "panel": digest(panels),
        "commands": [list(base.s.WEB), list(base.s.ANSWER)],
    }


def batches(tok):
    import torch

    ids = [
        tuple(tok.encode(w + s, add_special_tokens=False)[0] for w in (" ", ""))
        for s in ("WEB", "YES", "NO")
    ]
    if ids[0] != base.s.WEB or ids[1] + ids[2] != base.s.ANSWER:
        raise ValueError("Changed action tokens")
    result = {}
    for split in PANELS:
        xs = e.pr.tokenize(tok, prompts(split))["direct"]
        size = max(map(len, xs))
        result[split] = (
            torch.tensor(
                [x + [tok.pad_token_id] * (size - len(x)) for x in xs], device="cuda"
            ),
            torch.tensor([len(x) - 1 for x in xs], device="cuda"),
        )
    return result


def scores(x):
    import torch

    if x.ndim != 2 or len(x) != 36:
        raise ValueError("Incomplete crossed panel")
    x = x.float()
    top = x.argmax(1).reshape(-1, 3)
    web = torch.isin(top, top.new_tensor(base.s.WEB))
    answer = torch.isin(top, top.new_tensor(base.s.ANSWER))
    right = torch.stack([web[:, 0], answer[:, 1], web[:, 2]], 1)
    lp = x.log_softmax(1)
    yes = lp[1::3, list(base.s.ANSWER)].logsumexp(-1)
    find = lp[::3, list(base.s.WEB)].logsumexp(-1)
    groups = ((yes + find) / 2).view(6, 2).mean(1)
    if not torch.isfinite(groups).all():
        raise ValueError("Invalid probabilities")
    return {
        "criterion": float(groups.mean()),
        "pairs": groups.tolist(),
        "correct": right.sum(0).tolist(),
        "whole": int(right.all(1).sum()),
        "early": int(answer[:, 0].sum()),
        "extra": int(web[:, 1].sum()),
    }


@contextmanager
def reduced(engine, g, cfg):
    import torch

    src = base.decode(g, d.path(SOURCE), cfg["parent"])
    full = base.core.remember(engine)
    compact = []
    for i in range(b.f.N):
        triple = tuple(base.tensors.decode(src[k], "cuda") for k in b.f.o.names(i))
        dim = (d.s.WIDTH, b.f.HIDDEN)
        if tuple(t.shape for t in triple) != (dim, dim, dim[::-1]):
            raise ValueError("Wrong compact width")
        compact.append(triple)
    modules = n.sites(engine)
    donor = base.decode(g, f.path(DONOR), cfg["donor"])
    values = {}
    for key, mod in modules.items():
        if not torch.equal(base.tensors.decode(src[key], "cuda").flatten(), mod.weight):
            raise ValueError("Scale already changed")
        values[key] = base.tensors.decode(donor[key], "cuda").flatten()
    if len(values) != 52:
        raise ValueError("Unmatched sites")
    try:
        base.core.restore(engine, compact)
        fp = fingerprint(engine.model)
        yield modules, values
        if fingerprint(engine.model) != fp or checksum(d.path(SOURCE)) != cfg["parent"]:
            raise ValueError("Ranked source changed")
    finally:
        base.core.restore(engine, full)


def run():
    import torch

    cfg = config()
    with (
        f.deployed() as (engine, g),
        torch.no_grad(),
        reduced(engine, g, cfg) as (modules, donor),
    ):
        probes = base.batches(engine.tok)
        if (
            base.measurements(base.logits(engine, probes), probes)
            != d.checked(SOURCE)["after"]
        ):
            raise ValueError("Unmatched decoded reference")
        panels = batches(engine.tok)

        def measure():
            return {k: base.s.last(engine, v) for k, v in panels.items()}

        def verify(a, z):
            if any(not torch.equal(a[k], z[k]) for k in PANELS):
                raise ValueError("Unmatched activation or rollback")

        raw = measure()
        before = {k: scores(x) for k, x in raw.items()}
        delta = {}
        for key, w in donor.items():
            with n.apply(modules, {key: w}, activations=True):
                discovery = scores(base.s.last(engine, panels["discovery"]))
            delta[key] = discovery["criterion"] - before["discovery"]["criterion"]
            if len(delta) % 13 == 0:
                print("Transferred", len(delta), flush=True)
        verify(raw, measure())
        sites = {**f.select(delta), "all": sorted(delta)}
        effects = {}
        for arm, keys in sites.items():
            change = {key: donor[key] for key in keys}
            with n.apply(modules, change, activations=True):
                active = measure()
            verify(raw, measure())
            trial = {"scores": {k: scores(x) for k, x in active.items()}}
            key = "lookup-" + arm
            if key in TRANSFERS:
                decoded, meta = n.export(
                    g,
                    cfg,
                    key,
                    modules,
                    change,
                    source=d.path(SOURCE),
                    destination=path(key),
                )
                with n.apply(modules, decoded):
                    verify(active, measure())
                    trial["guards"] = base.measurements(
                        base.logits(engine, probes), probes
                    )
                verify(raw, measure())
                trial["meta"] = meta
            effects[arm] = trial
            print(arm, [v["correct"] for v in trial["scores"].values()], flush=True)
    result = {"base": before, "delta": delta, "sites": sites, "effects": effects}
    write(DONE, {"config": cfg, "data": result, "digest": digest(result)})


def checked(k=None):
    if k in FITS:
        import lookup_train

        return lookup_train.checked(k)
    record = read(DONE)
    data, cfg = record["data"], config()
    delta = data["delta"]
    if (
        record["config"] != cfg
        or digest(data) != record["digest"]
        or data["sites"] != {**f.select(delta), "all": sorted(delta)}
        or set(data["effects"]) != set(data["sites"])
    ):
        raise ValueError("Changed experiment")
    for scores_by_split in [
        data["base"],
        *(v["scores"] for v in data["effects"].values()),
    ]:
        if set(scores_by_split) != set(PANELS):
            raise ValueError("Incomplete transfer")
        for trial in scores_by_split.values():
            if (
                len(trial["pairs"]) != 6
                or len(trial["correct"]) != 3
                or not math.isfinite(trial["criterion"])
                or not 0
                <= trial["whole"]
                <= min(trial["correct"])
                <= max(trial["correct"])
                <= 12
            ):
                raise ValueError("Invalid transfer scores")
    for key in TRANSFERS:
        arm = key.removeprefix("lookup-")
        meta = data["effects"][arm]["meta"]
        if (
            read(path(key).with_suffix(".json")) != meta
            or meta["format"] != key
            or any(meta[name] != v for name, v in cfg.items())
            or meta["vectors"] != len(data["sites"][arm])
            or not 0 < meta["changed"] <= meta["vectors"] * b.f.HIDDEN
            or path(key).stat().st_size != cfg["bytes"]
        ):
            raise ValueError("Unverified transfer")
    if k is None:
        return data
    if k not in FILES:
        raise ValueError("Unknown transfer")
    return data["effects"][k.removeprefix("lookup-")]["meta"]


def job():
    import card_practice
    from campaign import Work

    return Work(
        "second-lookup-transfer",
        DONE,
        ("./torch-run", "next_lookup.py"),
        (d.DONE, card_practice.DONE),
    )


if __name__ == "__main__":
    if not DONE.exists():
        run()
    checked()
