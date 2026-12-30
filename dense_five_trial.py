"""Use four predicted counts and a final student choice on each held puzzle."""

import sys
from pathlib import Path

import dense_five_fit as fit
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

s = fit.src
a, p = s.a, s.parent
BASE = "plain"
OFFSET = "prior"
RESET = "reopen"
ORDER = (BASE, fit.RAW, fit.CHANGE, OFFSET, fit.SHUFFLED, RESET)


def marker(k):
    if k not in ORDER:
        raise ValueError(k)
    return s.ROOT / (k + ".json")


def prompts(parts):
    return [s.prompt(name, claims) for names, _, claims in parts for name in names]


def config(k):
    marker(k)
    data = fit.checked()
    ps = prompts(p.inputs())
    if len(ps) != 816 or set(ps) & set(s.compressed(s.training())):
        raise ValueError("Overlap with training")
    return {
        "version": 1,
        "source": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "probe": a.config(),
        "case": digest(p.inputs()),
        "key": k,
        "adapter": data["files"][k]["sha256"] if k in fit.ARMS else None,
        "offset": data["prior"] if k == OFFSET else [0.0] * 5,
    }


def act(parts, engine, offset):
    inputs = prompts(parts)
    batch = s.unpack(inputs, engine("count", s.unique(inputs)))
    totals = [max(range(5), key=lambda i: u[i + 2] + offset[i]) for _, _, u in batch]
    choices = [
        s.r.choice_prompt(totals[4 * i : 4 * i + 4], t[1]) for i, t in enumerate(parts)
    ]
    replies = s.unpack(choices, engine("choose", s.unique(choices)))
    return [
        (
            totals[4 * i : 4 * i + 4],
            t[0][max(range(4), key=lambda j: u[7 + j])],
            n + sum(row[0] for row in batch[4 * i : 4 * i + 4]),
        )
        for i, (t, (n, _, u)) in enumerate(zip(parts, replies, strict=True))
    ]


def checked(k, file=None):
    doc = read(file or marker(k))
    cfg = config(k)
    data = doc["data"]
    if (
        doc["config"] != cfg
        or doc["digest"] != digest(data)
        or set(data) != {"count", "choose"}
        or any(
            len(u) != 11 or not 6 < n <= 512
            for packet in data.values()
            for n, t, u in packet["rows"]
        )
    ):
        raise ValueError("Changed five-decision test")
    out = act(p.inputs(), lambda name, ps: data[name], cfg["offset"])
    if k in (RESET, OFFSET):
        base = read(marker(BASE))
        if base["config"] != config(BASE) or digest(base["data"]) != base["digest"]:
            raise ValueError("Altered baseline")
        for stage in ("count",) if k == OFFSET else ("count", "choose"):
            if base["data"][stage]["rows"] != data[stage]["rows"]:
                raise ValueError("Different replay")
    return out


def run(k):
    if marker(k).exists():
        checked(k)
        return
    cfg = config(k)
    if checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"]:
        raise ValueError("Changed deployment")
    adapter = fit.path(k) if k in fit.ARMS else None
    data = {}

    def engine(name, ps):
        print(k, name, len(ps), flush=True)
        data[name] = a.run(ps, "five-" + k + "-" + name, adapter)
        return data[name]

    act(p.inputs(), engine, cfg["offset"])
    if checksum(a.t.model(a.t.BASE)) != cfg["probe"]["model"] or config(k) != cfg:
        raise ValueError("Changed weights")
    tmp = marker(k).with_suffix(".pending")
    write(tmp, {"config": cfg, "data": data, "digest": digest(data)})
    checked(k, tmp)
    tmp.replace(marker(k))
    print("Verified", k, flush=True)


def jobs():
    from campaign import Work

    prev = p.marker(p.RESET)
    for k in ORDER:
        yield Work(
            "five-logic-" + k,
            marker(k),
            (*a.d.job().command[:-2], "dense_five_trial.py", k),
            (fit.DONE, prev, p.s.SEAL),
        )
        prev = marker(k)


if __name__ == "__main__":
    run(sys.argv[1])
