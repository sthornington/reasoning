"""Blind counting transfer, then complete decisions on unchanged puzzle prompts."""

import itertools
import sys
from pathlib import Path

import dense_count_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

c, a = fit.c, fit.a
r = c.r
RESET = "reopen"
ORDER = (fit.BASE, fit.GAIN, fit.BONUS, fit.INVERSE, fit.RANDOM, RESET)
MODES = ("counts", "puzzles")
TYPES = ("repeat", "reword", "reverse", "color", "length")


def marker(k, mode):
    if k not in ORDER or mode not in MODES:
        raise ValueError("Unknown count test")
    return c.ROOT / mode / (k + ".json")


def examples():
    for k in (c.TRAIN, c.REPEAT):
        for s, b in zip(c.prompts(k), c.BITS, strict=True):
            yield ("repeat" if k == c.TRAIN else "reword", s, b.count(0))
    for b in c.BITS:
        words = ", ".join(a.LABELS[i] for i in b)
        yield (
            "reverse",
            f"Answers in order: {words}. How many of these four answers are NO? Give only one number written as a word: zero, one, two, three or four.",
            b.count(1),
        )
        colors = ", ".join(("blue", "red")[i] for i in b)
        yield (
            "color",
            f"Four cards in order: {colors}. How many of these cards are blue? Give just the number as a word.",
            b.count(0),
        )
    for n in (3, 5, 6):
        for b in itertools.product((0, 1), repeat=n):
            if b.count(0) <= 4:
                entries = " / ".join(a.LABELS[i] for i in b)
                yield (
                    "length",
                    f"List: {entries}. How many times does YES occur in this list? Reply with a number spelled out as one word.",
                    b.count(0),
                )


def evaluate(mode, engine, bias):
    def stage(key, prompts):
        raw = engine(key, prompts)
        if (
            raw["prompts"] != digest(prompts)
            or len(raw["rows"]) != len(prompts)
            or raw["seconds"] <= 0
        ):
            raise ValueError("Wrong prompts")
        if key == "count" and bias:
            return {
                **raw,
                "rows": [
                    [n, t, [*s[:4], s[4] + bias, *s[5:]]] for n, t, s in raw["rows"]
                ],
            }
        return raw

    if mode == "counts":
        items = [x for _, x, _ in examples()]
        if len(set(items)) != 160 or len(items) != 160:
            raise ValueError("Unexpected test count")
        responses = stage("count", items)
        return [max(range(5), key=lambda i: s[i + 2]) for _, _, s in responses["rows"]]
    if mode != "puzzles":
        raise ValueError(mode)
    return r.act(r.inputs(), stage, 0.0)


def key(k):
    return fit.BASE if k == RESET else k


def config(k, mode):
    marker(k, mode)
    info = fit.records()
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "adapter": checksum(fit.path(key(k))),
        "model": a.config()["model"],
        "key": k,
        "mode": mode,
        "bias": info["bonus"] if k == fit.BONUS else 0.0,
        "inputs": digest(list(examples()) if mode == "counts" else r.inputs()),
    }


def checked(k, mode, file=None):
    doc = read(file or marker(k, mode))
    data = doc["data"]
    cfg = config(k, mode)
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != (set(r.STAGES) if mode == "puzzles" else {"count"})
    ):
        raise ValueError("Mismatched count run")
    values = evaluate(mode, lambda label, ps: data[label], cfg["bias"])
    if k in (fit.BASE, fit.BONUS, RESET):
        if mode == "counts":
            if data["count"]["rows"][:16] != c.original()[0]:
                raise ValueError("Changed count scores")
        else:
            ref = read(r.marker(fit.BASE))["data"]
            for stage in ("judge", "count") if k == fit.BONUS else r.STAGES:
                if data[stage]["rows"] != ref[stage]["rows"]:
                    raise ValueError("Changed original logits")
        if k in (fit.BONUS, RESET):
            ref = read(marker(fit.BASE, mode))["data"]
            for stage in data:
                if stage == "choose" and k == fit.BONUS:
                    continue
                if data[stage]["rows"] != ref[stage]["rows"]:
                    raise ValueError("Replay failed")
    return values


def run(k, mode):
    dest = marker(k, mode)
    if dest.exists():
        checked(k, mode)
        return
    dest.parent.mkdir(exist_ok=True)
    cfg = config(k, mode)
    if checksum(a.t.model(a.t.BASE)) != cfg["model"]:
        raise ValueError("Changed base")
    data = {}

    def engine(label, prompts):
        print(k, label, len(prompts), flush=True)
        data[label] = a.run(
            prompts, "counts-" + mode + "-" + k + "-" + label, fit.path(key(k))
        )
        return data[label]

    evaluate(mode, engine, cfg["bias"])
    if config(k, mode) != cfg or checksum(a.t.model(a.t.BASE)) != cfg["model"]:
        raise ValueError("Changed deployment")
    tmp = dest.with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    result = checked(k, mode, tmp)
    tmp.replace(dest)
    if mode == "counts":
        print(
            k,
            {
                name: sum(
                    y == v
                    for (t, _, y), v in zip(examples(), result, strict=True)
                    if t == name
                )
                for name in TYPES
            },
            flush=True,
        )
    else:
        print(k, "verified all", len(result), "puzzles", flush=True)


def jobs(mode):
    from campaign import Work

    prev = c.marker(c.REPEAT) if mode == "counts" else marker(RESET, "counts")
    for k in ORDER:
        yield Work(
            "count-" + mode + "-" + k,
            marker(k, mode),
            (*a.d.job().command[:-2], "dense_count_trial.py", k, mode),
            (fit.DONE, prev),
        )
        prev = marker(k, mode)


if __name__ == "__main__":
    run(*sys.argv[1:])
