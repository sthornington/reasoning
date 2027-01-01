"""Test serialized last-layer edits, first on held pairs and then autonomous tools."""

import sys
from pathlib import Path

import dense_scale_lookup_fit as fit
import dense_scale_serving as service
from binding_portable import checksum
from skills_probe import digest
from width_study import read

tr, p, f, j = fit.trace, fit.p, fit.f, fit.j
HELD = tr.TEST
TOOLS = (service.SERVED, service.ALONE)
SCRIPT = Path(__file__)


def order(size, mode):
    if mode not in (HELD, *TOOLS):
        raise ValueError("Invalid setting")
    first = () if mode == HELD else (fit.BASE,)
    return (*first, *fit.arms(size), fit.RESTORE)


def marker(size, mode, name):
    if name not in order(size, mode):
        raise ValueError("Unregistered edit")
    return fit.marker(size).parent / mode / (name + ".json")


def setup(size, name):
    ref = fit.deployment(size, name)[1]
    template = service.original(f.ZERO)["config"]
    return (
        {k: template[k] for k in ("runtime", "panel", "mode", "budget", "batch")}
        | ref
        | {"role": "decision-" + size + "-" + name}
    )


def config(size, mode, name):
    marker(size, mode, name)
    return {
        "driver": checksum(SCRIPT),
        "size": size,
        "mode": mode,
        "edit": name,
        "capture": read(tr.marker(size, HELD))["digest"],
        "fit": read(fit.marker(size))["digest"],
        "files": fit.deployment(size, name)[1],
        "protocol": tr.native.checked()
        if mode == HELD
        else service.config(mode, f.ZERO),
    }


def checked(size, mode, name, file=None):
    if mode == HELD and name == fit.BASE:
        return tr.checked(size, HELD)
    path = marker(size, mode, name)
    data = j.c.load(file or path, config(size, mode, name))
    if mode == HELD:
        raw = path.with_suffix(".bin")
        if data["sha"] != checksum(raw) or not 0 < data["seconds"] < 7200:
            raise ValueError("Changed scores")
        if name == fit.RESTORE and data["sha"] != checksum(
            tr.marker(size, HELD).with_suffix(".bin")
        ):
            raise ValueError("Original logits changed")
        return tr.scores(raw.read_bytes(), len(p.samples(HELD)), False)
    cfg = setup(size, name)
    results = data["results"]
    scores = service.live.groups(
        {"config": cfg, "digest": digest(results), "data": results}, cfg
    )
    seq = service.validate(mode, data["trace"], results)
    if [x[0] for x in seq] != service.reference_ids():
        raise ValueError("Different input tokenization")
    if name == fit.RESTORE or (name == fit.BASE and size == tr.WIDE):
        base = (
            marker(size, mode, fit.BASE)
            if name == fit.RESTORE
            else service.marker(mode, f.ZERO)
        )
        other = read(base)["data"]
        if other["trace"] != data["trace"] or any(
            results[label]["rows"] != other["results"][label]["rows"]
            for label, _ in service.PANELS
        ):
            raise ValueError("Original requests did not replay")
    return scores, seq, results


def autonomous(size, mode, name, path):
    _, ref, files = fit.deployment(size, name)
    cfg = setup(size, name)
    records = []

    def create(client, task, slots):
        obj = service.g.e.Student(client, task, slots)
        records.append([])
        service.capture(obj.engine, mode, records[-1])
        return obj

    verify = f.d.tr.r.t.a.verify
    verify(ref, files)
    data = service.live.search.collect(
        cfg["role"],
        cfg["panel"],
        files[0],
        cfg,
        files[1],
        path.with_suffix(".log"),
        student_factory=create,
    )
    verify(ref, files)
    return {"results": data, "trace": records}


def run(size, mode, name):
    path = marker(size, mode, name)
    if path.is_file():
        return checked(size, mode, name)
    path.parent.mkdir(exist_ok=True, parents=True)
    cfg = config(size, mode, name)
    if mode == HELD:
        doc = tr.measure(
            path, fit.deployment(size, name), p.samples(mode), tr.native.EXE, 0
        )
    else:
        doc = autonomous(size, mode, name, path)
    j.c.save(path, cfg, doc, lambda file: checked(size, mode, name, file))
    print("Verified reloaded lookup edit", size, mode, name, flush=True)


def jobs(size, mode):
    from campaign import Work

    deps = [fit.marker(size), tr.marker(size, HELD)]
    if mode != HELD:
        deps.extend(
            (
                marker(size, HELD, fit.RESTORE),
                service.marker(mode, f.ZERO),
                service.VERIFY,
            )
        )
    for name in order(size, mode):
        dest = marker(size, mode, name)
        yield Work(
            "lookup-edit-" + size + "-" + mode + "-" + name,
            dest,
            (*j.c.d.job().command[:-2], SCRIPT.name, size, mode, name),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
