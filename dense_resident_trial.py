"""Verify paired decisions and tool use with the same combined adapter throughout."""

import sys
from pathlib import Path

import dense_resident_fit as f
from binding_portable import checksum
from skills_probe import digest
from width_study import read

c, p, m = f.c, f.p, f.m
v, tool = c.prior, c.prior.tool
ROOT = c.ROOT / "deployed"


def marker(k, tools=False):
    f.path(k)
    return ROOT / (k + ("-tools" if tools else "") + ".json")


def identity(k):
    path = f.path(k)
    if k in f.ARMS:
        expected = f.checked()["edits"][k]["sha256"]
    elif k == f.OLD:
        expected = c.f.checked()["files"][c.f.POST]["tools"]["sha256"]
    else:
        expected = c.f.prior.files()[c.PAD]["sha256"]
    if checksum(path) != expected or path.stat().st_size != c.pad().stat().st_size:
        raise ValueError("Unverified combined adapter")
    return expected


def provenance(k):
    return {
        "resident": checksum(Path(__file__)),
        "adapter": identity(k),
        "role": "resident-thought-" + k,
        "experiment": read(f.DONE)["digest"],
    }


def setup(k):
    return dict(
        provenance(k),
        base=c.f.net.config(v.BASE),
        exe=checksum(c.f.net.n.EXE),
        prompts=digest([q.prompt for q in v.earlier.rows()]),
    )


def verified(k, file=None):
    doc = m.load(file or marker(k), setup(k))
    reference = read(v.marker(v.BASE))
    if digest(reference["data"]) != reference["digest"]:
        raise ValueError("Mismatched history")
    # Reference checks length and finite scores. The controller changes the answers.
    v.validate(doc, reference["data"]["rows"], "combined")
    if k == f.RESET and doc["rows"] != verified(f.PAD)["rows"]:
        raise ValueError("Failed resident score replay")
    return doc


def config(k, mode):
    return {**tool.config(tool.RESET, mode), **provenance(k)}


def checked(k, mode="tools", file=None):
    doc = read(file or marker(k, True))
    scores = tool.trial.groups(doc, config(k, mode))
    orig = read(marker(k))
    if (
        orig["config"]["adapter"] != doc["config"]["adapter"]
        or orig["config"]["base"]["model"] != doc["config"]["model"]
        or digest(orig["data"]) != orig["digest"]
    ):
        raise ValueError("Changed files between tasks")
    if k in (f.PAD, f.OLD, f.RESET):
        src = {
            f.PAD: c.f.prior.marker(c.PAD),
            f.OLD: v.marker(c.f.POST, True),
            f.RESET: marker(f.PAD, True),
        }[k]
        previous = read(src)
        if (
            previous["digest"] != digest(previous["data"])
            or previous["config"]["adapter"] != doc["config"]["adapter"]
            or tool.trial.replay(doc, "direct") != tool.trial.replay(previous, "direct")
        ):
            raise ValueError("Resident tool replay failed")
    return scores


def run(k, kind):
    if kind not in ("scores", "tools"):
        raise ValueError("Unknown independent task")
    tools = kind == "tools"
    dest = marker(k, tools)
    if dest.exists():
        return (checked if tools else verified)(k)
    ROOT.mkdir(parents=True, exist_ok=True)
    if tools:
        tool.trial.evaluate(k, kind, c.f.net.n.MODEL, dest, f.path(k), config, checked)
    else:
        cfg = setup(k)
        doc = p.execute(v.earlier.rows(), f.path(k), False, dest)
        m.save(dest, cfg, doc, lambda tmp: verified(k, tmp))
        print("Matched resident decisions", k, len(doc["rows"]), flush=True)


def jobs():
    from campaign import Work

    yield f.job()
    prev = f.DONE
    for kind in ("scores", "tools"):
        for k in f.ORDER:
            dest = marker(k, kind == "tools")
            yield Work(
                "resident-thought-" + kind + "-" + k,
                dest,
                (*c.f.net.n.job().command[:-1], "dense_resident_trial.py", k, kind),
                (prev, marker(k) if kind == "tools" else v.marker(v.RESET)),
            )
            prev = dest


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
