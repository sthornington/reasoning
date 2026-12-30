"""Copy a frozen rank-one change to Dual without tuning its factors or scale."""

import math
import subprocess
import sys
import tempfile
from pathlib import Path

import dense_turn_broad as prior
from binding_portable import checksum
from skills_probe import digest
from width_study import read

m, h, n = prior.m, prior.h, prior.native
b, p, v, s, w = h.b, h.p, h.v, n.s, m.w
PARENT, RESET, ARMS = h.START, prior.RESET, m.ARMS
TOOLS, PANEL = prior.TOOLS, prior.PANEL
ROOT = m.ROOT / "parent"
PLAN, FIRST = (ROOT / name for name in ("plan.json", "openings.json"))


def adapter(arm):
    if arm in (PARENT, RESET):
        return h.z.adapter(PARENT)
    if arm not in ARMS:
        raise ValueError("Wrong file")
    return ROOT / (arm + ".gguf")


def marker(arm, mode):
    prior.path(arm, mode)
    return ROOT / (arm + "-" + mode + ".json")


def config():
    base, spec = s.files(s.WIDE)
    if base[1] != adapter(PARENT) or checksum(base[1]) != spec["adapter"]:
        raise ValueError("Changed parent")
    return {
        "code": [
            checksum(Path(x))
            for x in (__file__, prior.__file__, m.__file__, n.__file__)
        ],
        "base": spec,
        "source": read(m.DONE)["digest"],
        "source_files": m.planned()["files"],
        "guards": digest(w.fit_inputs(w.m.checked()["tokens"][1])[1]),
        "motivation": read(prior.path(m.NEW, PANEL))["digest"],
    }


def transplant(cut, donor):
    import torch

    a, b = (t.clone() for t in cut)
    x, y = donor
    if (
        len(a) != 4
        or b.shape[1] != 4
        or a.shape != x.shape
        or b.shape != y.shape
        or a.dtype != x.dtype
        or b.dtype != y.dtype
        or a[-1].count_nonzero()
        or not x[-1].count_nonzero()
        or not y[:, -1].count_nonzero()
    ):
        raise ValueError("Expected an empty rank and a compatible donor")
    a[-1].copy_(x[-1])
    b[:, -1].copy_(y[:, -1])
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("Bad weights")
    return a, b


def planned(file=PLAN):
    data = m.t.c.load(file, config())
    energy = data["energy"]
    if (
        len(energy) != 4
        or sorted(energy, reverse=True) != energy
        or not math.isclose(sum(energy), 1)
        or energy[-1] < 0
        or set(data["files"]) != set(ARMS)
        or len(set(data["files"].values()) | {checksum(adapter(PARENT))}) != 4
    ):
        raise ValueError("Invalid sorted edit")
    for name, expected in data["files"].items():
        path = adapter(name)
        if (
            checksum(path) != expected
            or path.stat().st_size != adapter(PARENT).stat().st_size
        ):
            raise ValueError("Deployment drift")
    return data


def prepare():
    import torch

    if PLAN.exists():
        return planned()
    ROOT.mkdir(parents=True, exist_ok=True)
    m.checked()
    cfg = config()
    token = w.m.checked()["tokens"][1]
    ids, guards = w.fit_inputs(token)
    gg, engine, params = h.z.load()
    if m.f.SITES[-1] != 25 or len(guards) != 672:
        raise ValueError("Changed calibration")
    before = m.q.m.base.fingerprint(engine.model)
    files = {}
    with torch.no_grad():
        batches = m.f.batches(engine, ids)
        initial = w.predict(engine, params, batches, token)
        histories = m.collect(engine, params, guards)
        cut, _, _, energy = m.remove(params[-1], histories)
        for name in ARMS:
            last = (
                cut if name == m.DROP else transplant(cut, w.load(gg, m.path(name))[-1])
            )
            weights = [*params[:-1], last]
            expected = w.predict(engine, weights, batches, token)
            saved = m.q.fit.down_lora.export(
                gg, adapter(name), weights, layers=m.f.SITES, alpha=8
            )
            if not all(
                torch.equal(x, y)
                for old, new in zip(weights, saved, strict=True)
                for x, y in zip(old, new, strict=True)
            ):
                raise ValueError("Changed on export")
            m.f.replay(expected, w.predict(engine, saved, batches, token))
            files[name] = checksum(adapter(name))
        m.f.replay(initial, w.predict(engine, params, batches, token))
    if m.q.m.base.fingerprint(engine.model) != before:
        raise ValueError("Parent not restored")
    print("Verified exported slots. Energy fractions", energy, flush=True)
    m.t.c.save(PLAN, cfg, {"files": files, "energy": energy}, planned)


def first_config():
    return {
        "plan": read(PLAN)["digest"],
        "files": planned()["files"],
        "native": s.built(),
        "histories": digest(w.held(w.m.checked()["tokens"][1])),
    }


def verify_counts(data):
    if set(data) != set(w.SPLITS):
        raise ValueError("Missing histories")
    for k, total in w.SPLITS.items():
        if set(data[k]) != set(ARMS) or len({row[0] for row in data[k].values()}) != 1:
            raise ValueError("Different parent or missing arm")
        for a, b, c in data[k].values():
            if not all(
                type(x) is int and 0 <= x <= total for x in (a, b, c)
            ) or not abs(a - b) <= c <= min(total, 2 * total - a - b):
                raise ValueError("Inconsistent opening counts")


def inspected(file=FIRST):
    data = m.t.c.load(file, first_config())
    verify_counts(data)
    return data


def prefill():
    if FIRST.exists():
        return inspected()
    cfg = first_config()
    model, parent = s.verify(s.WIDE)
    token = w.m.checked()["tokens"][1]
    items = w.held(token)
    with tempfile.TemporaryDirectory(dir=ROOT) as tmp:

        def observe(path):
            return n.native_choices((model, path), items, Path(tmp))

        orig = observe(parent)
        result = {k: {} for k in items}
        for arm in ARMS:
            now = observe(adapter(arm))
            for k in items:
                result[k][arm] = [
                    orig[k].count(token),
                    now[k].count(token),
                    sum(a != b for a, b in zip(orig[k], now[k], strict=True)),
                ]
            print("Checked native prefill", arm, flush=True)
        if orig != observe(parent):
            raise ValueError("Parent changed on reload")
    m.t.c.save(FIRST, cfg, result, inspected)


def tool_config(arm, mode):
    marker(arm, mode)
    inspected()
    cfg = h.tool_config(h.RESET, mode)
    actual = checksum(adapter(arm))
    if (actual == cfg["adapter"]) != (arm == RESET):
        raise ValueError("Wrong parent")
    return {
        **cfg,
        "role": "parent-slot-" + arm,
        "adapter": actual,
        "prefill": read(FIRST)["digest"],
        "parent_slot": checksum(Path(__file__)),
    }


def tool_results(arm, mode=TOOLS, file=None):
    doc = read(file or marker(arm, mode))
    results = v.t.groups(doc, tool_config(arm, mode))
    if arm == RESET and v.t.replay(doc, "direct") != v.t.replay(
        read(h.original()), "direct"
    ):
        raise ValueError("Catalog rollback failed")
    return results


def catalog(arm):
    dest = marker(arm, TOOLS)
    if dest.exists():
        return tool_results(arm)
    h.BASE.checked(h.BASE.key(b.K, b.DUAL), TOOLS)
    v.t.evaluate(
        arm, TOOLS, s.files(s.WIDE)[0][0], dest, adapter(arm), tool_config, tool_results
    )


def layout(arm, study):
    marker(arm, PANEL)
    tool_results(arm)
    tool_results(RESET)
    setup = h.ref.layout(b.K, b.DUAL, study)
    h.ref.verify(setup)
    cfg, views, ids, model, parent = setup
    target = adapter(arm)
    if parent != adapter(PARENT) or parent.stat().st_size != target.stat().st_size:
        raise ValueError("Wrong parent or file size")
    for mode, (plan, _, _) in views.items():
        plan.update(role="parent-slot-" + arm + "-" + mode, adapter=checksum(target))
    cfg.update(
        parent_slot=checksum(Path(__file__)),
        plans={k: t[0] for k, t in views.items()},
        catalog=read(marker(arm, TOOLS))["digest"],
        prefill=read(FIRST)["digest"],
    )
    result = cfg, views, ids, model, target
    h.ref.verify(result)
    return result


def checked(arm, study):
    setup = layout(arm, study)
    return setup[0], *p.checked(b.DUAL, marker(arm, PANEL), setup)


def panel(arm):
    study = h.f.dataset()
    dest = marker(arm, PANEL)
    if dest.exists():
        return checked(arm, study)
    setup = layout(arm, study)
    cfg, views, ids, model, target = setup
    log = dest.with_suffix(".log")
    with (
        log.open("w") as err,
        subprocess.Popen(
            [str(p.EXE), str(model), str(target)],
            env=p.env(),
            text=True,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
        ) as proc,
    ):
        try:
            if proc.stdout.readline().strip() != "READY":
                raise ValueError("Bad launch")
            records = h.collect(proc, ids, views)
            proc.stdin.close()
            if proc.stdout.read().strip() != "VERIFIED" or proc.wait() != 0:
                raise ValueError("Incomplete panel")
        finally:
            if proc.poll() is None:
                proc.terminate()
    text = log.read_text(errors="replace")
    if "offloaded 27/27 layers to GPU" not in text:
        raise ValueError("Unexpected device")
    for entry in records.values():
        entry["buffers"] = p.budgets(text, b.DUAL, adapter=True)
        entry["checksum"] = digest(entry)
    h.ref.verify(setup)
    h.f.c.save(dest, cfg, records, lambda path: p.checked(b.DUAL, path, setup))
    print("Verified parent transfer", arm, flush=True)


def jobs():
    from campaign import Work

    cmd = (*h.f.c.d.job().command[:-2], "dense_parent_slot.py")
    yield Work(
        "parent-slot-export",
        PLAN,
        ("./torch-run", "dense_parent_slot.py", "export"),
        (m.DONE, prior.path(m.NEW, PANEL)),
    )
    yield Work("parent-slot-first", FIRST, (*cmd, "first"), (PLAN, s.READY))
    for arm in (*ARMS, RESET):
        deps = (FIRST, h.original())
        if arm == RESET:
            deps += tuple(marker(k, TOOLS) for k in ARMS)
        yield Work(
            "parent-slot-tools-" + arm, marker(arm, TOOLS), (*cmd, TOOLS, arm), deps
        )
    for arm in ARMS:
        yield Work(
            "parent-slot-panel-" + arm,
            marker(arm, PANEL),
            (*cmd, PANEL, arm),
            (
                marker(RESET, TOOLS),
                marker(arm, TOOLS),
                p.READY,
                h.f.TEACHER,
                h.ref.marker(b.K, b.DUAL),
            ),
        )


if __name__ == "__main__":
    from route_revision import report_identifiers

    with report_identifiers():
        {"export": prepare, "first": prefill, TOOLS: catalog, PANEL: panel}[
            sys.argv[1]
        ](*sys.argv[2:])
