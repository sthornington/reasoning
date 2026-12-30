"""Measure exported files with the ordinary native decoder and its existing controllers."""

import subprocess
import sys
import tempfile
from pathlib import Path

import dense_width_slot as e
from binding_portable import checksum
from skills_probe import digest
from width_study import read

u, s, b, c, w = e.u, e.s, e.b, e.c, e.w
n, h, p, v = u.n, u.h, u.p, u.v
ref = n.ref
TOOLS, BROAD, RULES, RESET = u.TOOLS, u.PANEL, n.RULES, u.RESET
STUDENTS = {s.LOCAL: ref.LOCAL, s.WIDE: u.PARENT}


def first(k):
    return e.folder(k) / "first.json"


def prefill_spec(k):
    e.checked(k)
    return {
        "trial": checksum(Path(__file__)),
        "native": s.built(),
        "replay": read(e.result(k))["digest"],
        "spec": e.replay_config(k),
    }


def inspected(k, file=None):
    data = c.load(file or first(k), prefill_spec(k))
    validate_counts(data)
    return data


def validate_counts(data):
    e.validate(data)
    for panel in data.values():
        for old, new, changed, lost in panel.values():
            gain = new - old + lost
            if type(lost) is not int or not (
                lost <= old and gain >= 0 and lost + gain <= changed
            ):
                raise ValueError("Impossible losses")


def prefill(k):
    if first(k).exists():
        return inspected(k)
    cfg = prefill_spec(k)
    model, source = s.verify(k)
    token = w.m.checked()["tokens"][1]
    items = w.held(token)
    with tempfile.TemporaryDirectory(dir=e.folder(k)) as tmp:

        def observe(path):
            return n.native_choices((model, path), items, Path(tmp))

        before = observe(source)
        outcomes = {key: {} for key in items}
        for arm in e.ARMS:
            new = observe(e.adapter(k, arm))
            for key in items:
                old, now = before[key], new[key]
                outcomes[key][arm] = [
                    old.count(token),
                    now.count(token),
                    sum(x != y for x, y in zip(old, now, strict=True)),
                    sum(
                        x == token and y != token for x, y in zip(old, now, strict=True)
                    ),
                ]
            print("Verified native openings", k, arm, flush=True)
        if observe(source) != before:
            raise ValueError("Original no longer replays")
    c.save(first(k), cfg, outcomes, lambda file: inspected(k, file))


def marker(k, arm, task):
    if task == RULES:
        if k not in STUDENTS or arm not in (u.ARMS if k == s.WIDE else e.ARMS):
            raise ValueError("Unregistered rule comparison")
    elif task in (TOOLS, BROAD):
        if k not in e.WIDTHS or (arm not in e.ARMS and (arm != RESET or task != TOOLS)):
            raise ValueError("Invalid broad comparison")
    else:
        raise ValueError("Unknown task")
    return e.ROOT / (k + "-" + arm + "-" + task + ".json")


def deployment(k, arm):
    if k == s.WIDE:
        u.inspected()
        return u.adapter(arm), read(u.FIRST)["digest"]
    inspected(k)
    return (s.files(k)[0][1] if arm == RESET else e.adapter(k, arm)), read(first(k))[
        "digest"
    ]


def original(k):
    return h.BASE.marker(k, b.DUAL, TOOLS)


def catalog_spec(k, arm):
    marker(k, arm, TOOLS)
    target, prefill = deployment(k, arm)
    cfg = h.BASE.config(h.BASE.key(k, b.DUAL), TOOLS)
    if (
        cfg["mode"] != "direct"
        or cfg["budget"] != 24
        or cfg["model"] != s.files(k)[1]["model"]
        or ((cfg["adapter"] == checksum(target)) != (arm == RESET))
    ):
        raise ValueError("Changed deployment")
    return {
        **cfg,
        "role": f"width-slot-{k}-{arm}",
        "adapter": checksum(target),
        "prefill": prefill,
        "baseline": read(original(k))["digest"],
        "trial_driver": checksum(Path(__file__)),
        "native_trial": checksum(Path(v.t.__file__)),
    }


def tools(k, arm, file=None):
    doc = read(file or marker(k, arm, TOOLS))
    result = v.t.groups(doc, catalog_spec(k, arm))
    if arm == RESET and v.t.replay(doc, "direct") != v.t.replay(
        read(original(k)), "direct"
    ):
        raise ValueError("Reopening changed action sequences")
    return result


def catalog(k, arm):
    dest = marker(k, arm, TOOLS)
    if dest.exists():
        return tools(k, arm)
    h.BASE.checked(h.BASE.key(k, b.DUAL), TOOLS)
    v.t.evaluate(
        arm,
        TOOLS,
        s.files(k)[0][0],
        dest,
        deployment(k, arm)[0],
        lambda a, mode: catalog_spec(k, a),
        lambda a, mode, file: tools(k, a, file),
    )


def layout(k, arm, task, panel):
    marker(k, arm, task)
    target, revision = deployment(k, arm)
    if task == RULES:
        cfg, views, ids, (model, old) = ref.setup(STUDENTS[k], panel)
        ref.verify((cfg, views, ids, (model, old)))
        cfg.update(
            adapter=checksum(target), baseline=read(ref.marker(STUDENTS[k]))["digest"]
        )
        name = "views"
    elif task == BROAD:
        tools(k, arm)
        tools(k, RESET)
        cfg, views, ids, model, old = h.ref.layout(k, b.DUAL, panel)
        h.ref.verify((cfg, views, ids, model, old))
        cfg.update(
            catalog=read(marker(k, arm, TOOLS))["digest"],
            baseline=read(h.ref.marker(k, b.DUAL))["digest"],
        )
        name = "plans"
    else:
        raise ValueError("Use tool controller")
    if (
        old.stat().st_size != target.stat().st_size
        or cfg["bytes"] != model.stat().st_size + target.stat().st_size
    ):
        raise ValueError("Changed deployment size")
    cfg.update(prefill=revision, transfer=checksum(Path(__file__)))
    for mode, record in views.items():
        record[0].update(
            role=f"width-slot-{k}-{arm}-{task}-{mode}", adapter=checksum(target)
        )
    if cfg[name] != {k: v[0] for k, v in views.items()}:
        raise ValueError("Detached plans")
    setup = (
        (cfg, views, ids, (model, target))
        if task == RULES
        else (cfg, views, ids, model, target)
    )
    verifier(task)(setup)
    return setup


def verifier(task):
    return ref.verify if task == RULES else h.ref.verify


def scores(task, setup, file):
    cfg, views, *_ = setup
    if task == RULES:
        data = c.load(file, cfg)
        return ref.compare(data, views), data
    return p.checked(b.DUAL, file, setup)


def checked(k, arm, task, panel):
    setup = layout(k, arm, task, panel)
    return setup[0], *scores(task, setup, marker(k, arm, task))


def run(k, arm, task):
    dest = marker(k, arm, task)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if task == TOOLS:
        return catalog(k, arm)
    panel = ref.g.study() if task == RULES else h.f.dataset()
    if dest.exists():
        return checked(k, arm, task, panel)
    if task == RULES:
        ref.checked(STUDENTS[k], panel)
    else:
        h.ref.checked(k, b.DUAL, panel)
    setup = layout(k, arm, task, panel)
    cfg, views, ids = setup[:3]
    paths = setup[3] if task == RULES else setup[3:]
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), *map(str, paths)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Startup failed")
            records = {
                mode: p.collect(proc, ids, mode, *views[mode][:2]) for mode in p.ORDERS
            }
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Missing native replay")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected device")
    for doc in records.values():
        doc["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        doc["checksum"] = digest(doc)
    verifier(task)(setup)
    c.save(dest, cfg, records, lambda file: scores(task, setup, file))
    print(
        "Verified native transfer",
        k,
        arm,
        task,
        "path changes",
        sum(map(bool, records[b.CHANGED]["divergence"])),
        flush=True,
    )


def jobs():
    from campaign import Work

    cmd = (*ref.g.c.d.job().command[:-2], "dense_width_slot_trial.py")

    def trial(k, arm, task, *deps):
        return Work(
            f"width-slot-{k}-{task}-{arm}",
            marker(k, arm, task),
            (*cmd, k, arm, task),
            deps,
        )

    for k in e.WIDTHS:
        yield e.job(k)
        yield Work(
            "width-slot-native-" + k, first(k), (*cmd, k), (e.result(k), s.READY)
        )
    for k, prior in STUDENTS.items():
        for arm in e.ARMS if k == s.LOCAL else u.ARMS:
            yield trial(
                k,
                arm,
                RULES,
                first(k) if k == s.LOCAL else u.FIRST,
                p.READY,
                ref.g.TEACHER,
                ref.marker(prior),
            )
    for k in e.WIDTHS:
        for arm in e.ARMS:
            yield trial(k, arm, TOOLS, first(k), original(k))
        yield trial(k, RESET, TOOLS, *(marker(k, a, TOOLS) for a in e.ARMS))
        for arm in e.ARMS:
            yield trial(
                k,
                arm,
                BROAD,
                marker(k, arm, TOOLS),
                marker(k, RESET, TOOLS),
                p.READY,
                h.f.TEACHER,
                h.ref.marker(k, b.DUAL),
            )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        if len(sys.argv) == 2:
            prefill(sys.argv[1])
        else:
            run(*sys.argv[1:])
