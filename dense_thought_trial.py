"""Evaluate saved before and after fits on identical prompts and real catalog actions."""

import math
import sys
from pathlib import Path

import dense_predict_trial as earlier
import dense_thought_fit as fit
from binding_portable import checksum
from skills_probe import digest
from width_study import read

p, net, m = fit.p, fit.net, fit.m
tool = earlier.tool
BASE, RESET = earlier.BASE, earlier.RESET
ORDER = (BASE, *fit.ARMS, RESET)
SEARCH = (*fit.ARMS, RESET)
ROOT = fit.ROOT / "trial"


def marker(k, tools=False):
    if k not in (SEARCH if tools else ORDER):
        raise ValueError("Unregistered edit")
    return ROOT / (k + ("-tools" if tools else "") + ".json")


def adapter(k, tools=False):
    marker(k, tools)
    if k in fit.ARMS:
        return fit.path(k, tools)
    return tool.path(tool.RESET) if tools else None


def setup(k):
    marker(k)
    meta = fit.checked()["files"]
    return {
        "source": checksum(Path(__file__)),
        "fit": read(fit.DONE)["digest"],
        "key": k,
        "base": net.config(BASE),
        "exe": checksum(net.n.EXE),
        "prompts": digest([q.prompt for q in earlier.rows()]),
        "adapter": meta[k]["solo"]["sha256"] if k in fit.ARMS else None,
    }


def validate(data, ref, k):
    rows = data["rows"]
    if (
        len(rows) != 4 * p.N + p.N // 2
        or not 0 < data["seconds"] < 1e6
        or any(
            len(v) != len(net.a.IDS) or not all(map(math.isfinite, v))
            for _, _, v in rows
        )
        or [z[0] for z in rows] != [z[0] for z in ref]
        or k in (BASE, RESET)
        and rows != ref
    ):
        raise ValueError("Question order changed or failed replay")
    return data


def verified(k, file=None):
    data = m.load(file or marker(k), setup(k))
    reference = read(earlier.marker(BASE))
    if reference["digest"] != digest(reference["data"]):
        raise ValueError("Original decision history changed")
    return validate(data, reference["data"]["rows"], k)


def config(k, mode):
    cfg = tool.config(tool.RESET, mode)
    if k != RESET:
        cfg.update(adapter=fit.checked()["files"][k]["tools"]["sha256"])
    return dict(
        cfg,
        source_driver=checksum(Path(__file__)),
        role="thought-" + k,
        study=read(fit.DONE)["digest"],
    )


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    results = tool.trial.groups(doc, config(k, mode))
    if k == RESET and tool.trial.replay(doc, "direct") != tool.trial.replay(
        read(tool.REFERENCE), "direct"
    ):
        raise ValueError("Failed action replay")
    return results


def run(k, kind):
    if kind not in ("tools", "scores"):
        raise ValueError("Unknown trial")
    tools = kind == "tools"
    dest = marker(k, tools)
    if dest.exists():
        return (checked if tools else verified)(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    if tools:
        tool.trial.evaluate(
            k, "tools", net.n.MODEL, dest, adapter(k, True), config, checked
        )
    else:
        cfg = setup(k)
        data = p.execute(earlier.rows(), adapter(k), False, dest)
        m.save(dest, cfg, data, lambda tmp: verified(k, tmp))
        print("Verified thought decisions", k, len(data["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield from fit.jobs()
    prev = fit.DONE
    for name, series, ref in (
        ("scores", ORDER, earlier.marker(RESET)),
        ("tools", SEARCH, fit.prior.marker(fit.prior.RESET)),
    ):
        for k in series:
            file = marker(k, name == "tools")
            yield Work(
                "thought-" + name + "-" + k,
                file,
                (*net.n.job().command[:-1], "dense_thought_trial.py", k, name),
                (prev, ref),
            )
            prev = file


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
