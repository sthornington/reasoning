"""Precommitted transfer to new name sets after freezing the gate files."""

import sys
from functools import lru_cache

import rule_align_trial as trial
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

t, d, a = trial.t, trial.d, trial.a
w = t.q.w
s = w.s
ROOT = a.ROOT / "fifth"
INPUTS = ROOT / "inputs.json"
SEED = 847527
CASES = "ba4e201f24b8d116d4d9ef154823177ade14e56ad7abbd01e08177e113474a2b"
TOKENS = "06bad0654937335e75bbd40a1a6739e8e5f7e3d83e7d55cb4e38ad9cbcc8a46f"
LONG = ("original", "same")
SHORT = ("original", "same", "pooled", "opposite", "restore")


@lru_cache(maxsize=1)
def questions():
    earlier = tuple(x for b in t.PANELS.values() for x in b.questions())
    qs = w.build(seed=SEED, exclude=earlier, prefix="independent")
    if digest(qs) != CASES or len(qs) != 144:
        raise ValueError("Changed fresh panel")
    return qs


def requests():
    return w.r.live.pr.prompts(questions(), [])


def verified(ids):
    req = requests()
    if digest((req, ids)) != TOKENS:
        raise ValueError("Changed tokenization")
    return {
        b: dict(zip(req, ids[tag], strict=True))
        for b, tag in ((24, "direct"), (768, "deliberating"))
    }


def marker(k, budget):
    if budget not in (24, 768) or k not in (
        "teacher",
        *(LONG if budget == 768 else SHORT),
    ):
        raise ValueError("Unknown deployment")
    folder = ROOT if k == "teacher" else ROOT / "by-prompt"
    return folder / str(budget) / (k + ".json")


def prepare():
    from campaign import Work

    return Work(
        "rule-fifth-inputs",
        INPUTS,
        ("./torch-run", "rule_fifth.py", "inputs"),
        (a.DONE,),
    )


def job(k, budget):
    import rule_forecast
    from campaign import Work

    deps = [INPUTS, a.DONE, rule_forecast.DONE]
    if k == "teacher":
        if budget != 768:
            raise ValueError("One teacher load for both budgets")
        cmd = s.job("teacher", 768).command[:-3]
    else:
        deps.append(trial.marker("restore"))
        cmd = ("flock", ".local/gpu.lock", "python3", "-u", "memory_watch.py")
        order = SHORT if budget == 24 else LONG
        if k != order[0]:
            deps.append(marker(order[order.index(k) - 1], budget))
    return Work(
        f"rule-fifth-{budget}-{k}",
        marker(k, budget),
        (*cmd, "rule_fifth.py", k, str(budget)),
        tuple(deps),
    )


def ordered_examples(book, qs, budget):
    # The tokenizer caches sorted keys. Score in puzzle order, keeping pairs adjacent.
    prompts = [(w.r.live.DIRECT, q.prompt) for q in qs]
    if len(set(prompts)) != len(qs) or any(
        set(book[b]) != set(prompts) for b in (24, 768)
    ):
        raise ValueError("Unmatched prompt keys")
    extended = [book[768][p] for p in prompts]
    if len(extended) != 144 or any(
        seq[-1] != 34 or len(seq) + 768 > 1024 for seq in extended
    ):
        raise ValueError("Insufficient context")
    long = [(seq, q.answer) for seq, q in zip(extended, qs, strict=True)]
    groups = long
    if budget == 24:
        groups = {
            "brief": [
                (book[24][p], q.answer) for p, q in zip(prompts, qs, strict=True)
            ],
            "extended": [(seq + d.reserve.END, label) for seq, label in long],
        }
        for (x, _), (y, _) in zip(groups["brief"], groups["extended"], strict=True):
            if (
                x[-4:] != [34, *d.reserve.END]
                or x[16:] != y[137:]
                or x[:15] != y[:15]
                or len(y) + 24 > 384
            ):
                raise ValueError("Different question or answer boundary")
    return groups


def config(k, budget):
    marker(k, budget)
    if k == "teacher":
        raise ValueError("Teacher uses its own sealed plan")
    groups = ordered_examples(verified(read(INPUTS)), questions(), budget)
    forecast_inputs = a.g.panel_prompts(sys.modules[__name__])
    for i, (brief, extended, names) in enumerate(forecast_inputs):
        label = w.r.NAMES[names[0]]
        expected = (extended, label)
        if budget == 24:
            valid = (
                groups["brief"][i] == (brief, label)
                and groups["extended"][i] == expected
            )
        else:
            tokens, answer = groups[i]
            valid = (tokens + d.reserve.END, answer) == expected
        if not valid:
            raise ValueError("Decoder and activation probe disagree on case identity")
    cfg, _ = t.config()
    if cfg != read(t.DONE)["config"]:
        raise ValueError("Timed baseline changed")
    file = cfg["model"] if k not in a.METHODS else a.checked()["files"][k]["sha256"]
    return {
        "version": 2,
        "name": k,
        "model": file,
        "rows": cfg["rows"],
        "schedule": digest(cfg),
        "source": checksum(d.CPP if budget == 768 else t.CPP),
        "prompts": digest(groups),
        "tokens": TOKENS,
        "budget": budget,
    }, groups


def check(k, budget, groups, data):
    if budget == 24:
        t.validate(data, groups)
        if len(data["responses"]) != 64 or (
            k == "restore" and data["responses"] != checked("original", 24)["responses"]
        ):
            raise ValueError("Unmatched baseline replay")
    else:
        d.validate(data)


def checked(k, budget):
    if k == "teacher":
        return s.checked(k, budget, sys.modules[__name__])[0]
    doc = read(marker(k, budget))
    cfg, groups = config(k, budget)
    if cfg != doc["config"] or digest(doc["data"]) != doc["digest"]:
        raise ValueError("Stale transfer trial")
    check(k, budget, groups, doc["data"])
    return doc["data"]


def run(k, budget):
    task = job(k, budget)
    if k == "teacher":
        return s.run(k, budget, sys.modules[__name__])
    cfg, groups = config(k, budget)
    path = a.path(k) if k in a.METHODS else a.m.t.path(a.m.BASE)
    if checksum(path) != cfg["model"]:
        raise ValueError("Wrong input file")
    out = task.marker
    out.parent.mkdir(parents=True, exist_ok=True)
    log = out.with_suffix(".log")
    if budget == 24:
        data = trial.direct(path, cfg, groups, log)
    else:
        data = d.execute(cfg, groups, log, path=path)
    check(k, budget, groups, data)
    if cfg != config(k, budget)[0] or checksum(path) != cfg["model"]:
        raise ValueError("Changed deployment")
    write(out, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, budget)
    print(task.key, "verified")


if __name__ == "__main__":
    if sys.argv[1:] == ["inputs"]:
        ids = s.tokenize(requests())
        verified(ids)
        write(INPUTS, ids)
    else:
        run(sys.argv[1], int(sys.argv[2]))
