"""Write decision-selected layer edits and recheck the full answer predictions."""

import math

import rule_choice_map as c
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, q = c.t, c.q
ROOT = t.ROOT / "decisions"
DONE = ROOT / "choices.json"
PARENT = t.PARENT
ARMS = ("choice-joint", "choice-trim")
CONTROLS = {ARMS[0]: (PARENT, "trade-high", ARMS[1]), ARMS[1]: (PARENT, "trim-only")}
PIN = "8bc3e405fca59fcc6d5b59f47829b6a1db610a5941da7d0e4d982f456ec287c2"


def path(name):
    if name not in ARMS:
        raise ValueError("Unknown choice file")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def job():
    from campaign import Work

    return Work(
        "rule-choice-groups", DONE, ("./torch-run", "rule_choice_files.py"), (t.DONE,)
    )


def config():
    return {
        "version": 1,
        "base": t.f.config(),
        "groups": read(t.DONE)["digest"],
        "answers": digest(c.examples()),
        "tokens": PIN,
        "site": c.SITE,
        "arms": list(ARMS),
    }


def layout(name, change):
    ids, columns = c.gather(*change)
    drops = t.narrow.layout()
    drops[c.SITE] = sorted(set(range(t.cut.COUNT)) - set(ids))
    sizes = [t.cut.COUNT - len(v) for v in drops]
    if sizes[c.SITE] != (t.cut.KEEP if name == ARMS[0] else t.cut.KEEP - 3):
        raise ValueError("Wrong number of packed groups")
    return [{name: {"drop": x}} for x in drops], sizes, columns


def validate_predictions(data):
    if set(data) != set(c.SKILLS):
        raise ValueError("Missing response type")
    for v in data.values():
        if len(v) != c.SIZE or any(
            type(ok) is not bool or not 0 <= loss < math.inf for ok, loss in v
        ):
            raise ValueError("Invalid decision measurements")


def validate(data, prior):
    cohorts = data["cohorts"]
    if set(cohorts) != set(c.STAGES) or set(data["files"]) != set(ARMS):
        raise ValueError("Missing study")
    train = cohorts["selection"]
    for stage, split in cohorts.items():
        if set(split["singles"]) != (
            set(c.singles()) if stage == "selection" else set()
        ) or set(split["tests"]) != {*c.TRIPLES, "trim", "swap", "prior-trim"}:
            raise ValueError("Unregistered intervention")
        for rec in [
            split["baseline"],
            *split["singles"].values(),
            *split["tests"].values(),
        ]:
            validate_predictions(rec)
    plans = c.combinations(train["baseline"], train["singles"])
    previous = prior["selection"]
    plans["swap"] = [previous["remove-low"], previous["restore-high"]]
    plans["prior-trim"] = [previous["remove-low"], []]
    best = c.best(train["baseline"], train["tests"])
    if data["choices"] != plans or data["winner"] != best:
        raise ValueError("Winner changed")
    for name, rule, ref in zip(
        ARMS, (best, "trim"), ("trade-high", "trim-only"), strict=True
    ):
        record = data["files"][name]
        if any(
            record[k] != prior["files"][ref][k]
            for k in ("bytes", "parameters", "widths", "adapter")
        ):
            raise ValueError("Deployment size mismatch")
        if record["tests"] != {k: v["tests"][rule] for k, v in cohorts.items()}:
            raise ValueError("Reload changed decision scores")


def records(file=None):
    doc = read(file or DONE)
    data = doc["data"]
    if doc["config"] != config() or doc["digest"] != digest(data):
        raise ValueError("Changed decision experiment")
    validate(data, t.records())
    for key, v in data["files"].items():
        if (
            path(key).stat().st_size != v["adapter"]
            or model(key).stat().st_size + v["adapter"] != v["bytes"]
        ):
            raise ValueError("Size changed")
    return data


def checked(file=None):
    data = records(file)
    for key, v in data["files"].items():
        if checksum(path(key)) != v["sha256"] or checksum(model(key)) != v["model"]:
            raise ValueError("Changed deployment")
    return data


def study(gg, engine, small, src, base):
    from contextlib import ExitStack

    tokens = c.encode(engine.tok)
    if digest(tokens) != PIN:
        raise ValueError("Changed training input")
    batches = {
        k: {skill: q.pack(engine, items) for skill, items in v.items()}
        for k, v in tokens.items()
    }

    def measure():
        return {k: c.measure(engine, v) for k, v in batches.items()}

    wide = q.core.remember(engine)[c.SITE]
    weights = t.f.p.c.parent(gg)
    other = [i for i in q.LAYERS if i != c.SITE]
    cohorts = {}
    choices = None
    with (
        t.narrow.narrower(engine, small),
        q.fit.attach(engine, other, [weights[i] for i in other]),
    ):
        for k in c.STAGES:
            choices, cohorts[k] = c.survey(
                engine, batches[k], wide, weights[c.SITE], choices
            )
            if k == "selection":
                winner = c.best(cohorts[k]["baseline"], cohorts[k]["tests"])
                print("Locked joint choice", winner, flush=True)
            print("Checked complete answers", k, flush=True)
    files = {}
    previous = t.records()
    for name, key in zip(ARMS, (winner, "trim"), strict=True):
        change = choices[key]
        plans = layout(name, change)
        ids, _ = c.gather(*change)
        same = next(
            (k for k in t.ARMS if t.g.edit(k, previous["selection"])[0] == ids), None
        )
        if same:
            # Reuse the already audited file via local hard links, verifying all predictions.
            for origin, dest in (
                (t.model(same), model(name)),
                (t.path(same), path(name)),
            ):
                if not dest.exists():
                    dest.hardlink_to(origin)
                if not dest.samefile(origin):
                    raise ValueError("Conflicting identical file")
            record = previous["files"][same].copy()
            book = t.m.base.decode(gg, model(name), record["model"])
            params = t.f.p.c.parent(gg, path(name)) if min(plans[1]) == 24 else None
            if params is None:
                from torch import from_numpy

                adapter = gg.GGUFReader(str(path(name)))
                tensors = {v.name: v.data for v in adapter.tensors}
                params = [
                    tuple(
                        from_numpy(
                            tensors[t.cut.f.o.names(i)[2] + suffix].copy()
                        ).cuda()
                        for suffix in (".lora_a", ".lora_b")
                    )
                    for i in q.LAYERS
                ]
            with t.f.apply(engine, book, params):
                record["tests"] = measure()
            files[name] = record
        else:
            files[name] = t.publish_layout(
                gg,
                src,
                engine,
                base,
                weights,
                name,
                plans,
                model(name),
                path(name),
                measure,
            )
        if files[name]["tests"] != {k: v["tests"][key] for k, v in cohorts.items()}:
            raise ValueError("Deployment and cached layer disagree")
    with ExitStack() as stack:
        stack.enter_context(t.narrow.narrower(engine, small))
        stack.enter_context(q.fit.attach(engine, q.LAYERS, weights))
        if measure() != {k: v["baseline"] for k, v in cohorts.items()}:
            raise ValueError("Rollback failed")
    return {"choices": choices, "cohorts": cohorts, "winner": winner, "files": files}


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("highest")
    cfg = config()
    base = cfg["base"]["cut"]
    gg = t.m.base.tensors.library()
    src, _ = t.m.layer_trial.file_info(t.f.anchor.MODEL)
    book = t.m.base.decode(gg, src, base["parent"])
    small = t.narrow.verify_cut(gg, book, base)
    engine, _ = t.m.load_deployed(gg, book)
    before = t.m.base.fingerprint(engine.model)
    with torch.no_grad():
        data = study(gg, engine, small, gg.GGUFReader(str(src)), base)
    if (
        cfg != config()
        or before != t.m.base.fingerprint(engine.model)
        or checksum(src) != base["parent"]
        or checksum(t.narrow.MODEL) != base["base"]
        or checksum(t.narrow.path(PARENT)) != cfg["base"]["shield"]
    ):
        raise ValueError("Unrestored source")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified complete decision choices", flush=True)


if __name__ == "__main__":
    run()
