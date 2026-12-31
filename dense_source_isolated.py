"""Isolate each crossed catalog by replaying all preceding catalogs unmodified."""

import sys
from pathlib import Path

import dense_source_cross as x
from binding_portable import checksum
from width_study import read


def marker(a, b):
    path = x.marker(a, b)
    return path if a == b else path.parent / "isolated" / path.name


def jobs():
    from campaign import Work

    for w, (a, b) in zip(x.jobs(), x.PAIRS, strict=True):
        if a == b:
            yield w
        else:
            yield Work(
                w.key,
                marker(a, b),
                (*w.command[:-3], "dense_source_isolated.py", a, b),
                w.requires,
            )


def config(a, b):
    cfg, orig, own = x.parents(a, b)
    cfg.update(isolated=checksum(Path(__file__)))
    return cfg, orig, own


def checked(a, b, path=None):
    if a == b:
        return x.checked(a, b, path)
    cfg, orig, _ = config(a, b)
    doc = read(path or marker(a, b))
    hits = x.v.groups(doc, cfg)
    x.confirm(orig, x.v.replay(doc, "direct"), False)
    return hits, doc


def run(a, b):
    target = marker(a, b)
    if target.exists():
        return checked(a, b)
    cfg, orig, own = config(a, b)
    target.parent.mkdir(exist_ok=True, parents=True)
    model, adapter = x.t.paths(x.t.RESET) if b == x.D else x.pack.paths(b)
    if checksum(model) != cfg["model"]:
        raise ValueError("Wrong model")

    def collect(tag, create):
        return x.v.search.collect(
            cfg["role"],
            "direct",
            model,
            cfg,
            adapter,
            target.with_suffix("." + tag + ".log"),
            student_factory=create,
        )

    first = x.factory(orig, own)
    queue = iter((first, x.g.e.Student))
    left = collect("first", lambda *args: next(queue)(*args))
    right = collect("second", x.factory([own[0], orig[1]], own))
    if left["buffers"] != right["buffers"] or right["first"]["rows"] != own[0]:
        raise ValueError("Wrong preceding history")
    data = dict(left, second=right["second"])

    def check(file):
        hits, _ = checked(a, b, file)
        print(
            "Verified independent catalogs",
            a,
            b,
            {k: len(v) for k, v in hits.items()},
            flush=True,
        )

    x.trial.c.save(target, cfg, data, check)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
