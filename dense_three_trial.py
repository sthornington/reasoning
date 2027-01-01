"""Measure autonomous answers from the actual four-channel exports."""

import math
import sys
import time
from functools import cache
from pathlib import Path

import dense_scale_serving as serving
import dense_three_write as w
from binding_portable import checksum
from skills_probe import digest
from width_study import read

r, j = w.r, w.j
study = r.v.study().student()
SCRIPT = Path(__file__)
DIRECT, LONG, TOOLS = study.SHORT, study.LONG, "tools"
MODES = (DIRECT, TOOLS, LONG)


def marker(mode, name):
    if mode not in MODES or name not in w.ORDER:
        raise ValueError("Unknown intervention")
    return w.ROOT / mode / (name + ".json")


@cache
def inputs(mode):
    if mode == TOOLS:
        return serving.config(serving.SERVED, serving.f.ZERO)
    return {
        "tokens": digest(r.inputs()),
        "draws": r.config(r.m.MODEL),
        "runtime": study.t.t.search.c.m.runtime.checked(),
    }


def config(mode, name):
    return {
        "script": checksum(SCRIPT),
        "mode": mode,
        "label": name,
        "study": checksum(Path(study.__file__)),
        "client": checksum(Path(study.e.pr.__file__)),
        "reserve": checksum(Path(study.reserve.__file__)),
        "deployment": w.deployment(name)[1],
        "parameters": read(w.READY)["digest"],
        "inputs": inputs(mode),
    }


def plan(name):
    ref = w.deployment(name)[1]
    template = serving.original(serving.f.ZERO)["config"]
    return (
        {k: template[k] for k in ("runtime", "panel", "mode", "budget", "batch")}
        | ref
        | {"role": "three-" + name}
    )


def checked(mode, name, file=None):
    doc = j.c.load(file or marker(mode, name), config(mode, name))
    if mode == TOOLS:
        cfg = plan(name)
        serving.live.groups({"config": cfg, "data": doc, "digest": digest(doc)}, cfg)
        keys = [label for label, _ in serving.PANELS]
    else:
        keys = list(r.DRAWS)
        budget = study.reserve.BUDGET if mode == LONG else study.reserve.LIMIT
        if (
            not math.isfinite(sum(doc["buffers"].values()))
            or not 0 < sum(doc["buffers"].values()) < 1e6
        ):
            raise ValueError("Missing memory costs")
        for key, draw in r.DRAWS.items():
            qs = draw.study().panel().study()[r.tr.s.TEST]
            study.validate(qs, doc[key]["rows"], budget)
            if len(qs) != 384 or not 0 < doc[key]["seconds"] < 5400:
                raise ValueError("Incomplete draw")
    if name == w.RESET:
        old = checked(mode, w.ORIGINAL)
        if any(doc[k]["rows"] != old[k]["rows"] for k in keys):
            raise ValueError("Decision changed on rollback")
    return doc


def generate(mode, name, paths, log):
    model, adapter = paths
    if mode == TOOLS:
        cfg = plan(name)
        return serving.live.search.collect(
            cfg["role"], "direct", model, cfg, adapter, log
        )
    rt = study.t.t.search
    data = {}
    with (
        log.open("w") as stream,
        study.e.server(
            model,
            str(rt.c.m.runtime.SERVER),
            slots=study.SLOTS,
            log=stream,
            context_per_slot=study.e.pr.CONTEXT,
            show_buffers=True,
            adapter=adapter,
        ) as client,
    ):
        study.e.pr.check_template(client)
        rt.criterion.verify_adapter(client, adapter)
        for key, draw in r.DRAWS.items():
            qset = draw.study().panel()
            qs = qset.study()[r.tr.s.TEST]
            ids = r.inputs()[key]
            if any(
                client.tokens(qset.SYSTEM, qs[i].prompt) != ids[i]
                for i in range(0, len(ids), 47)
            ):
                raise ValueError("Different prompt")
            start = time.monotonic()
            rows = study.decode(client, ids, qs, mode)
            data[key] = {"rows": rows, "seconds": time.monotonic() - start}
        rt.criterion.verify_adapter(client, adapter)
    data["buffers"] = rt.criterion.t.budgets(
        log.read_text(errors="replace"), name, adapter=True
    )
    return data


def run(mode, name):
    dest = marker(mode, name)
    if dest.is_file():
        return checked(mode, name)
    dest.parent.mkdir(exist_ok=True, parents=True)
    cfg = config(mode, name)
    _, ref, paths = w.deployment(name)
    verify = r.tr.r.t.a.verify
    verify(ref, paths)
    data = generate(mode, name, paths, dest.with_suffix(".log"))
    verify(ref, paths)
    j.c.save(dest, cfg, data, lambda file: checked(mode, name, file))
    print("Validated autonomous generation", mode, name, flush=True)


def jobs(mode):
    from campaign import Work

    deps = [w.READY, r.DONE]
    if mode != DIRECT:
        deps.append(marker(DIRECT, w.RESET))
    for name in w.ORDER:
        dest = marker(mode, name)
        yield Work(
            "three-channel-" + mode + "-" + name,
            dest,
            (*j.c.d.job().command[:-2], SCRIPT.name, mode, name),
            tuple(deps),
        )
        deps.append(dest)


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        run(*sys.argv[1:])
