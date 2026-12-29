"""Reload two predicted combinations and their distance-matched controls."""

import sys

import rule_width_mix as mix
from binding_portable import checksum
from inquiry import write
from skills_probe import digest
from width_study import read

old, m, h, b, q = mix.old, mix.m, mix.h, mix.b, mix.q
ROOT = mix.ROOT / "deploy"
DONE = ROOT / "files.json"
PARENT = old.PARENT
reset = "mix-restored"
ARMS = tuple(f"mix-{size}-{mode}" for size in mix.ENDS for mode in ("ranked", "random"))
CONTROLS = {
    name: (
        PARENT,
        "during",
        *mix.ENDS[name.split("-")[1]],
        *([name.replace("ranked", "random")] if name.endswith("ranked") else []),
    )
    for name in ARMS
}


def job():
    from campaign import Work

    return Work(
        "rule-width-files", DONE, ("./torch-run", "rule_width_files.py"), (mix.DONE,)
    )


def path(name):
    if name not in ARMS:
        raise ValueError("Invalid width combination")
    return ROOT / (name + ".gguf")


def model(name):
    return path(name).with_suffix(".base.gguf")


def config():
    return {
        "version": 1,
        "effects": read(mix.DONE)["digest"],
        "source": mix.config(),
        "rank": m.files.RANK,
    }


def selection(effects, name):
    if name not in ARMS:
        raise ValueError("Unknown combination")
    _, size, mode = name.split("-")
    return effects[size]["chosen"][mode]


def verify(data, effects, original):
    controls = data["controls"]
    if set(controls) != {mix.WIDE, *old.ARMS} or set(data["files"]) != set(ARMS):
        raise ValueError("Missing reference")
    for name in controls:
        if set(controls[name]) != set(m.STAGES):
            raise ValueError("Missing split")
        for rows in controls[name].values():
            mix.validate(rows)
    if controls[mix.WIDE]["selection"] != effects[mix.WIDE]:
        raise ValueError("Wider predictions changed")
    for size, ends in mix.ENDS.items():
        for name, scan in zip(ends, effects[size]["scans"], strict=True):
            if controls[name]["selection"] != scan["base"]:
                raise ValueError("Endpoint changed")
    for name, v in data["files"].items():
        ref = original["files"][mix.ENDS[name.split("-")[1]][0]]
        widths = [
            (m.files.cut.COUNT - n) * m.files.cut.BLOCK
            for n in selection(effects, name)["layout"]
        ]
        if (
            set(v["tests"]) != set(m.STAGES)
            or v["widths"] != widths
            or any(v[k] != ref[k] for k in ("bytes", "parameters", "adapter"))
            or v["adapter"] != path(name).stat().st_size
            or v["bytes"] != v["adapter"] + model(name).stat().st_size
            or v["model"] in {original["files"][k]["model"] for k in old.ARMS}
        ):
            raise ValueError("Deployment is not a distinct matched combination")
        for rows in v["tests"].values():
            mix.validate(rows)
    if len({rec["model"] for rec in data["files"].values()}) != len(ARMS):
        raise ValueError("Duplicate deployment")


def records(file=None):
    doc = read(file or DONE)
    if doc["config"] != config() or doc["digest"] != digest(doc["data"]):
        raise ValueError("Changed deployment")
    frozen = read(mix.DONE)
    if frozen["config"] != mix.config() or frozen["digest"] != digest(frozen["data"]):
        raise ValueError("Changed screening record")
    verify(doc["data"], frozen["data"], old.records())
    return doc["data"]


def checked(file=None):
    mix.checked()
    data = records(file)
    for name, v in data["files"].items():
        if checksum(model(name)) != v["model"] or checksum(path(name)) != v["sha256"]:
            raise ValueError("Corrupted deployment")
    return data


def run():
    import torch

    ROOT.mkdir(parents=True, exist_ok=True)
    cfg = config()
    effects = mix.checked()
    source = old.r.SOURCE.checked()
    original = old.checked()
    gg, src, sha, engine = mix.load_model()
    parent = q.m.base.fingerprint(engine.model)
    panels = mix.prepare(engine)
    base = m.narrow.config()
    reader = gg.GGUFReader(str(src))
    data = {"controls": {}, "files": {}}
    with torch.no_grad():
        book = h.copies(engine, gg, source, all_masks=True)

        def measure():
            return {k: mix.measure(engine, examples) for k, examples in panels.items()}

        def assembled(layout):
            with b.change(engine, book, layout):
                return measure()

        full = [0] * h.DEPTH
        data["controls"][mix.WIDE] = assembled(full)
        for name in old.ARMS:
            data["controls"][name] = assembled(original["layouts"][name])
            print("Checked endpoint", name, flush=True)
        for name in ARMS:
            layout = selection(effects, name)["layout"]
            fresh = assembled(layout)
            packed = m.files.publish(
                sys.modules[__name__],
                gg,
                reader,
                engine,
                base,
                book,
                source["plans"],
                name,
                layout,
                measure,
            )
            if fresh != packed["tests"]:
                raise ValueError(
                    "Independent deployment differs from assembled projections"
                )
            data["files"][name] = packed
        if assembled(full) != data["controls"][mix.WIDE]:
            raise ValueError("Wider decision rollback failed")
    if (
        cfg != config()
        or checksum(src) != sha
        or q.m.base.fingerprint(engine.model) != parent
    ):
        raise ValueError("Original changed")
    tmp = DONE.with_suffix(".pending.json")
    write(tmp, {"config": cfg, "digest": digest(data), "data": data})
    checked(tmp)
    tmp.replace(DONE)
    print("Verified four combinations and all responses", flush=True)


if __name__ == "__main__":
    run()
